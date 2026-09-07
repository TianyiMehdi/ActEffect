# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

import argparse
import logging
import os
import random
import socket
import time
import numpy as np
import torch

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer


def _seed_everything(seed) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_policy(wrapper) -> None:
    """Run one discarded synthetic request before opening the server socket."""
    metadata = wrapper.metadata
    video_keys = list(metadata.get("video_keys", ()))
    state_dim = int(metadata.get("state_dim", 0) or 0)
    if not video_keys:
        raise ValueError("cannot warm up a policy whose metadata has no video_keys")
    example = {
        "image": [np.zeros((224, 224, 3), dtype=np.uint8) for _ in video_keys],
        "lang": "Warm up the robot policy.",
    }
    if metadata.get("uses_state"):
        if state_dim <= 0:
            raise ValueError("warmup metadata says uses_state but state_dim is not positive")
        example["state"] = np.zeros((1, state_dim), dtype=np.float32)

    started = time.perf_counter()
    output = np.asarray(wrapper.predict_action(examples=[example])["actions"])
    if output.ndim != 3 or not np.isfinite(output).all():
        raise ValueError(f"policy warmup returned invalid action array {output.shape}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    logging.info(
        "Policy warmup complete in %.3fs: shape=%s",
        time.perf_counter() - started,
        output.shape,
    )


def main(args) -> None:
    """Build the policy wrapper and start the websocket server.

    The wrapper now owns un-normalization + chunk_size discovery so that all
    eval clients (LIBERO / SimplerEnv / etc.) just need to forward `examples`
    and consume already-unnormalized actions from the response.
    """
    wrapper = PolicyServerWrapper(
        ckpt_path=args.ckpt_path,
        device="cuda",
        use_bf16=args.use_bf16,
        base_vlm_path=args.base_vlm_path,
        dino_model_path=args.dino_model_path,
    )

    _seed_everything(args.seed)
    if args.warmup:
        warmup_policy(wrapper)
        # Do not let the discarded warmup advance a requested deterministic run.
        _seed_everything(args.seed)
    if args.seed is not None:
        logging.info("Policy RNG seed: %d", args.seed)

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    # start websocket server; wrapper.metadata is sent at handshake.
    server = WebsocketPolicyServer(
        policy=wrapper,
        host=args.host,
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata=wrapper.metadata,
    )
    logging.info("server running ... metadata=%s", wrapper.metadata)
    server.serve_forever()


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument(
        "--base-vlm-path",
        default=None,
        help="Override framework.qwenvl.base_vlm from the saved training config.",
    )
    parser.add_argument(
        "--dino-model-path",
        default=None,
        help="Override framework.dinov3.model_path from the saved training config.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run one discarded synthetic inference before accepting clients.",
    )
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--idle_timeout", type=int, default=1800, help="Idle timeout in seconds, -1 means never close")
    return parser


def start_debugpy_once():
    """start debugpy once"""
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10095))
    print("🔍 Waiting for VSCode attach on 0.0.0.0:10095 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = build_argparser()
    args = parser.parse_args()
    if os.getenv("DEBUG", False):
        print("🔍 DEBUGPY is enabled")
        start_debugpy_once()
    main(args)

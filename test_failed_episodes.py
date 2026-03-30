#!/usr/bin/env python3
"""
Test specific failed episodes to validate adaptive parameter improvements.
Usage:
    python test_failed_episodes.py --dataset hm3dv1 --episodes "31,37,62,63,97"
"""

import subprocess
import sys
import os
import time
import argparse


def run_single_episode(dataset: str, episode_num: int, output_dir: str):
    """Run a single episode test."""
    cmd = [
        "python", "habitat_evaluation.py",
        f"--dataset", dataset,
        f"test_epi_num={episode_num}",
        f"++video_output_path={output_dir}",
        "need_video=true"
    ]
    
    print(f"\n{'='*60}")
    print(f"Testing episode {episode_num}")
    print(f"{'='*60}")
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    for line in process.stdout:
        print(line, end='')
    
    process.wait()
    return process.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (hm3dv1, mp3d)")
    parser.add_argument("--episodes", type=str, required=True, help="Comma-separated episode numbers")
    parser.add_argument("--output_dir", type=str, default="videos/failed_retest", help="Output directory")
    args = parser.parse_args()
    
    episodes = [int(e.strip()) for e in args.episodes.split(",")]
    output_dir = f"{args.output_dir}_{args.dataset}"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Testing {len(episodes)} failed episodes on {args.dataset}")
    print(f"Episodes: {episodes}")
    print(f"Output: {output_dir}")
    
    for ep in episodes:
        run_single_episode(args.dataset, ep, output_dir)
        time.sleep(2)
    
    print(f"\n{'='*60}")
    print("All tests completed!")
    print(f"Results saved to: {output_dir}/record.txt")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

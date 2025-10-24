#!/bin/bash


set -x
# source /vla/miniconda3/bin/activate gr00t_n15
SOURCE_PATH=$(pwd)
export PYTHONPATH=$SOURCE_PATH:$PYTHONPATH
source /vla/miniconda3/bin/activate robocasa

# defaults
# /vla/users/lijiayi/robocasa_datasets_sample/gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_sample_30

DEFAULT_ENV="gr1_unified/PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_Env"
DEFAULT_VIDEO_BASE="/vla/users/lijiayi/code/Isaac-GR00T/outputs_robocasa/videos"
DEFAULT_PORT=8281
DEFAULT_GPU=1

# initial values
ENV_NAME="$DEFAULT_ENV"
VIDEO_BASE="$DEFAULT_VIDEO_BASE"
PORT="$DEFAULT_PORT"
GPU="$DEFAULT_GPU"

cd /vla/users/lijiayi/code/GR00T_QwenVLA

usage() {
  echo "Usage: $0 [--env_name ENV] [--video_base_dir DIR] [--port PORT] [--gpu GPU]"
  echo "  --env_name        : environment name (default: $DEFAULT_ENV)"
  echo "  --video_base_dir  : base directory for videos (default: $DEFAULT_VIDEO_BASE)"
  echo "  --port            : server port to connect (default: $DEFAULT_PORT)"
  echo "  --gpu             : CUDA_VISIBLE_DEVICES index to use for client (default: $DEFAULT_GPU)"
  exit 1
}

# parse args
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env_name)
      ENV_NAME="${2:-}"; shift 2
      ;;
    --video_base_dir)
      VIDEO_BASE="${2:-}"; shift 2
      ;;
    --port)
      PORT="${2:-}"; shift 2
      ;;
    --gpu|--GPU)
      GPU="${2:-}"; shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Unknown argument: $1"; usage
      ;;
  esac
done

echo "Using env: $ENV_NAME"
echo "Using video base: $VIDEO_BASE"
echo "Using port: $PORT"
echo "Using GPU: $GPU"

export CUDA_VISIBLE_DEVICES="$GPU"

VIDEO_DIR="${VIDEO_BASE%/}/${ENV_NAME}"
mkdir -p "$VIDEO_DIR"

python3 scripts/simulation_service.py \
    --client \
    --env_name "$ENV_NAME" \
    --embodiment_tag gr1 \
    --max_episode_steps 720 \
    --n_envs 1 \
    --n_episodes 10 \
    --port "$PORT" \
# --video_dir "$VIDEO_DIR" \
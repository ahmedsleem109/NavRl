# CPU-only image: 2D simulator, training code and pretrained policies (no ROS / Gazebo).
FROM python:3.11-slim
WORKDIR /navrl
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY navrl ./navrl
RUN pip install --no-cache-dir -e .
COPY scripts ./scripts
COPY policies ./policies
COPY tests ./tests
CMD ["python", "scripts/eval_unseen.py", "policies/mixed_v1", "--scenario", "corridor_swap", \
     "--widths", "1.1", "--robots", "4", "--tasks", "16", "--envs", "16", "--seed0", "7000"]

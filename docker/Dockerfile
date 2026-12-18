FROM ros:jazzy-ros-base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git python3-pip python3-numpy python3-opencv python3-pil python3-pytest python3-yaml \
    python3-colcon-common-extensions ros-jazzy-xacro ros-jazzy-robot-state-publisher \
    ros-jazzy-control-msgs ros-jazzy-ros2-control ros-jazzy-joint-trajectory-controller \
    ros-jazzy-joint-state-broadcaster ros-jazzy-mecanum-drive-controller \
    ros-jazzy-vision-msgs ros-jazzy-tf2-ros ros-jazzy-message-filters \
    libegl1 libegl-mesa0 libgl1 libgles2 libgl1-mesa-dri libglfw3 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --break-system-packages "mujoco==4.0.1"

WORKDIR /platform
COPY platform.lock .
RUN set -e; while read -r name revision; do \
      git init -q "src/$name"; \
      git -C "src/$name" fetch -q --depth=1 "https://github.com/kittvnebluda/$name.git" "$revision"; \
      git -C "src/$name" checkout -q --detach "$revision"; \
      test "$(git -C "src/$name" rev-parse HEAD)" = "$revision"; \
    done < platform.lock; \
    source /opt/ros/jazzy/setup.bash; \
    colcon build --merge-install --cmake-args -DBUILD_TESTING=OFF

RUN python3 -m pip install --no-cache-dir --break-system-packages "pycollada==0.9.2"

ENV MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
    PYTHONPATH=/repo PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

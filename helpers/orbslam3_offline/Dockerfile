# Offline ORB-SLAM3 runs on `nano-explorer map record` datasets, on a laptop
# (ADDING_IMU.md, stage 2: monocular vs monocular-inertial vs gyro-aided
# monocular).
#
# Builds the ORB-SLAM3 copy inside the pyorbslam fork (the one the robot runs:
# same settings parser, System.RecentlyLostSeconds, no Pangolin viewer), without
# the Python binding, plus helpers/orbslam3_offline/orbslam3_offline.cc.
#
# Build (from the repo root; ~10-20 min):
#   docker build -t orbslam3-offline helpers/orbslam3_offline
#
# Run every seq* in ~/recordings, both modes, results in ~/orbslam3_results:
#   docker run --rm \
#     -v ~/recordings:/recordings:ro \
#     -v "$PWD/config/models":/config:ro \
#     -v ~/orbslam3_results:/results \
#     orbslam3-offline [SEQ ...]
# Options (docker run -e): MODES="mono mono_inertial" (also mono_gyro), STEP=1, SPEED=1.
# See run.sh.
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates \
        libopencv-dev libeigen3-dev libboost-serialization-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# The robot's pyorbslam build (branch jetson-b01-maxwell), with the opt-in
# gyro-aided motion model the runner's mono_gyro mode needs (with GyroAid off,
# mono runs as before). 724fa66: the robot is at 4dd9163, which only changes
# the Python binding, not built here. Pinned so results stay comparable; bump
# together with the Nano.
ARG PYORBSLAM_REPO=https://github.com/ahestevenz/pyorbslam.git
ARG PYORBSLAM_REF=724fa662fef3e3cf3340a4ef2b24b64e9722d3d3
RUN git clone "$PYORBSLAM_REPO" /pyorbslam \
    && git -C /pyorbslam checkout "$PYORBSLAM_REF"

# -march=native: not needed here, and GCC can't always resolve it inside a VM.
RUN grep -rl -e '-march=native' --include=CMakeLists.txt /pyorbslam/src \
        | xargs -r sed -i 's/-march=native//g' \
    && tar xzf /pyorbslam/src/ORB_SLAM3/Vocabulary/ORBvoc.txt.tar.gz \
        -C /pyorbslam/src/ORB_SLAM3/Vocabulary

# -j2: ORB-SLAM3's Optimizer.cc / G2oTypes.cc need several GB each at -O3
# (-j3 with -g ran Docker Desktop's 8 GB VM out of memory). If it still does:
# docker build --build-arg JOBS=1 ...
ARG JOBS=2
COPY CMakeLists.txt orbslam3_offline.cc /runner/
RUN cmake -S /runner -B /runner/build -DPYORBSLAM_SRC=/pyorbslam/src \
    && cmake --build /runner/build -j"$JOBS"

COPY run.sh /runner/
RUN chmod +x /runner/run.sh
ENTRYPOINT ["/runner/run.sh"]

# What builds the Linux package (app/package_linux.sh). AlmaLinux 9: glibc 2.34; GCC 14 links what
# its C++ library has in addition to the system's into the binary.
FROM docker.io/library/almalinux:9
RUN dnf -y install dnf-plugins-core epel-release && dnf config-manager --set-enabled crb && \
    dnf -y install gcc-toolset-14-gcc-c++ cmake ninja-build git python3.11 patchelf file \
        boost-devel tbb-devel \
        libX11-devel libXext-devel libXrandr-devel libXcursor-devel libXfixes-devel libXi-devel \
        libXScrnSaver-devel libXtst-devel libxkbcommon-devel wayland-devel wayland-protocols-devel \
        mesa-libEGL-devel mesa-libGL-devel mesa-libgbm-devel libdrm-devel libdecor-devel \
        alsa-lib-devel pulseaudio-libs-devel pipewire-devel dbus-devel ibus-devel systemd-devel && \
    dnf clean all
RUN dnf -y install ocl-icd && dnf clean all
ADD https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage /opt/appimagetool
ADD https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64 /opt/runtime
RUN chmod 755 /opt/appimagetool && chmod 644 /opt/runtime
ENV PATH=/opt/rh/gcc-toolset-14/root/usr/bin:$PATH

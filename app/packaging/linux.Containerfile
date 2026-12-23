# What builds the Linux package (app/package_linux.sh). AlmaLinux 9: glibc 2.34; GCC 14 links what
# its C++ library has in addition to the system's into the binary.
# (9.9-20261116)
FROM docker.io/library/almalinux@sha256:02df05719ef287ebd0df0a1eedb9172a00bd70703aed7b25660e426b8e0d6047
RUN dnf -y install dnf-plugins-core epel-release && dnf config-manager --set-enabled crb && \
    dnf -y install gcc-toolset-14-gcc-c++ cmake ninja-build git python3.11 patchelf file \
        boost-devel tbb-devel \
        libX11-devel libXext-devel libXrandr-devel libXcursor-devel libXfixes-devel libXi-devel \
        libXScrnSaver-devel libXtst-devel libxkbcommon-devel wayland-devel wayland-protocols-devel \
        mesa-libEGL-devel mesa-libGL-devel mesa-libgbm-devel libdrm-devel libdecor-devel \
        alsa-lib-devel pulseaudio-libs-devel pipewire-devel dbus-devel ibus-devel systemd-devel && \
    dnf clean all
RUN dnf -y install ocl-icd && dnf clean all
ADD https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage /opt/appimagetool
ADD https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64 /opt/runtime
RUN echo "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0  /opt/appimagetool" | sha256sum -c && \
    echo "2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d  /opt/runtime" | sha256sum -c
RUN chmod 755 /opt/appimagetool && chmod 644 /opt/runtime
ENV PATH=/opt/rh/gcc-toolset-14/root/usr/bin:$PATH

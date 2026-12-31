#!/bin/sh
export PATH="$HOME/.blood/bin:$PATH"
if [ -x "$HOME/.local/wgpu-native/bin/wgpu-clang" ]; then
    export BLOOD_CC="$HOME/.local/wgpu-native/bin/wgpu-clang"
fi

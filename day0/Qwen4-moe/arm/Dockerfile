# syntax=docker/dockerfile:1.6
# Export the verified Darwin artifacts with --output type=local,dest=./dist.
FROM scratch AS macos_release
ADD --checksum=sha256:119536b36119ea573c4ddde8d699c831c1ae1581d972aed32f1c425899fdded3 https://github.com/kevinzs2048/flagos-macos-runtime/releases/download/qwen4-moe-w4a8-m5pro-rc1/flagos-qwen4-moe-w4a8-m5pro-rc1.tar.gz /flagos-qwen4-moe-w4a8-m5pro-rc1.tar.gz
ADD --checksum=sha256:c1095ebb281e12125a2f5374b44e8d0f1a8b74626986f0d13fa27a47d3001a4a https://github.com/kevinzs2048/flagos-macos-runtime/releases/download/qwen4-moe-w4a8-m5pro-rc1/flagos-qwen4-moe-w4a8-m5pro-rc1.tar.gz.sha256 /flagos-qwen4-moe-w4a8-m5pro-rc1.tar.gz.sha256

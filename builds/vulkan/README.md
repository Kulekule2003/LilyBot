# Vulkan runtime

Run `..\setup.ps1` from the repository root to create this folder's `.venv`
and install the Vulkan-enabled `llama-cpp-python` build. The generated
environment is ignored by Git.

If pip has no matching prebuilt wheel and builds from source, install Visual
Studio C++ Build Tools, CMake, and the LunarG Vulkan SDK first. The setup script
passes `GGML_VULKAN=on` for that source-build case and verifies that the
resulting package reports GPU-offload support.

Lily selects this runtime through the build selector in the chat header. The
application restarts under this environment when switching from CPU to Vulkan.

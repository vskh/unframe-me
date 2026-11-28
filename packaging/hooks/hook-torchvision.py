from PyInstaller.utils.hooks import collect_dynamic_libs

# Current torchvision wheels load stable-ABI libraries indirectly with torch.ops.
binaries = collect_dynamic_libs(
    "torchvision", search_patterns=["*.so", "*.so.*", "*.pyd", "*.dll", "*.dylib"]
)
module_collection_mode = "pyz+py"

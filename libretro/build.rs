use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_embedded_det_vm_wasm)");
    println!("cargo::rerun-if-env-changed=RUFFLE_DET_VM_WASM");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap_or(&manifest_dir);

    let candidates = [
        env::var("RUFFLE_DET_VM_WASM").ok().map(PathBuf::from),
        Some(workspace_root.join("target/wasm32-unknown-unknown/release/ruffle_det_vm.wasm")),
        Some(manifest_dir.join("ruffle_det_vm.wasm")),
    ];

    for candidate in candidates.into_iter().flatten() {
        if candidate.is_file() {
            let abs = candidate.canonicalize().unwrap_or(candidate);
            println!("cargo::rerun-if-changed={}", abs.display());
            println!("cargo::rustc-cfg=has_embedded_det_vm_wasm");
            println!("cargo::rustc-env=EMBEDDED_DET_VM_WASM_PATH={}", abs.display());
            return;
        }
    }
}

// Desktop build on Windows: put the app icon into aiq.exe (Explorer, taskbar, .aiq files).
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "gui")]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rerun-if-changed=packaging/windows/aiq.rc");
        println!("cargo:rerun-if-changed=assets/aiq.ico");
        let _ = embed_resource::compile("packaging/windows/aiq.rc", embed_resource::NONE);
    }
}

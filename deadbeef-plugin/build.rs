fn main() {
    println!("cargo:rerun-if-changed=src/host.c");
    println!("cargo:rerun-if-env-changed=DEADBEEF_INCLUDE_DIR");
    let headers = std::env::var_os("DEADBEEF_INCLUDE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "/usr/include/deadbeef".into());
    for name in ["deadbeef.h", "gtkui_api.h"] {
        let path = headers.join(name);
        assert!(
            path.is_file(),
            "Missing {}. Set DEADBEEF_INCLUDE_DIR to the directory containing both DeaDBeeF headers.",
            path.display()
        );
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let flags = std::process::Command::new("pkg-config")
        .args(["--cflags", "gtk+-3.0"])
        .output()
        .unwrap();
    assert!(flags.status.success(), "GTK3 development files required");
    let mut build = cc::Build::new();
    build.include(headers);
    for f in std::str::from_utf8(&flags.stdout)
        .unwrap()
        .split_whitespace()
    {
        build.flag(f);
    }
    build.file("src/host.c").compile("host");
    println!("cargo:rustc-link-lib=gtk-3");
    println!("cargo:rustc-link-lib=glib-2.0");
    println!("cargo:rustc-link-lib=gobject-2.0");
}

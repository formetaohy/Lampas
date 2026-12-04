fn main() {
    if let Err(error) = lampas_cli::run() {
        eprintln!("lampas: {error}");
        std::process::exit(error.exit_code());
    }
}

use std::{env, path::Path};

use nextplay_mer::continuation;
use nextplay_mer::{catalog, storage::CatalogDatabase};

fn usage() {
    eprintln!(
        "Usage: nextplay-mer scan <music-directory> <catalog.sqlite> [population-model.json]\n       nextplay-mer init <store> <catalog> | ask|radio|report <store> | answer <store> <id> <choice> | audio <store> <id> <slot> <role>"
    );
}

fn run() -> Result<(), String> {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    if arguments.len() >= 2 && arguments[0] != "scan" {
        return continuation::run(&arguments).map_err(|e| e.to_string());
    }
    if !(3..=4).contains(&arguments.len()) || arguments[0] != "scan" {
        usage();
        return Err("invalid arguments".to_owned());
    }
    let model = arguments
        .get(3)
        .map(|p| {
            let text = std::fs::read_to_string(p).map_err(|e| e.to_string())?;
            nextplay_mer::model::Model::parse(&text).map_err(String::from)
        })
        .transpose()?;
    let mut database =
        CatalogDatabase::open(Path::new(&arguments[2])).map_err(|error| error.to_string())?;
    let completed_paths = database
        .current_paths()
        .map_err(|error| error.to_string())?;
    let mut succeeded = 0;
    let mut write_error = None;
    catalog::scan(
        Path::new(&arguments[1]),
        &completed_paths,
        |record| match record {
            Ok(record) => {
                if let Err(error) = database.write_track(&record) {
                    write_error = Some(error.to_string());
                } else {
                    succeeded += 1;
                }
            }
            Err(error) => eprintln!("warning: {error}"),
        },
    )
    .map_err(|error| error.to_string())?;
    if let Some(error) = write_error {
        return Err(error);
    }
    if let Some(model) = model {
        database.predict(&model).map_err(|e| e.to_string())?;
    }
    eprintln!("catalogued {succeeded} audio track(s)");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

//! Kernel errors, kept free of PyO3 so the kernels stay plain Rust. The
//! bindings map `Value` to `ValueError` and `Runtime` to `RuntimeError`.

#[derive(Debug)]
pub enum Error {
    Value(String),
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, Error>;

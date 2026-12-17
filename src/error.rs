#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum KtpError {
    #[error("model error: {0}")]
    Model(String),
    #[error("cannot read image: {0}")]
    Image(String),
}

//! `ktpcore serve`: HTTP server that loads the models once.
//!
//!   GET  /health     status, version, limits
//!   POST /ktp/read   multipart field `file`, or the image itself as the request body
//!
//! Images are processed in memory only and never written to disk. The access log has method,
//! path, status and latency only: no images, no fields, no NIKs.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ktpcore::{KtpError, Reader};
use serde_json::{Value, json};
use tokio::sync::Semaphore;

pub struct Options {
    pub addr: SocketAddr,
    pub max_upload_bytes: usize,
    pub concurrency: usize,
}

struct AppState {
    reader: Reader,
    /// Each read already uses several cores (parallel detection and line recognition), so only a
    /// few run at once; the others wait instead of slowing every request down.
    permits: Semaphore,
    opts: Options,
}

type Shared = Arc<AppState>;

struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }
}

impl From<KtpError> for ApiError {
    fn from(e: KtpError) -> Self {
        match e {
            KtpError::Image(m) => Self::new(StatusCode::BAD_REQUEST, "INVALID_IMAGE", m),
            other => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "MODEL_ERROR",
                other.to_string(),
            ),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({"error": {"code": self.code, "message": self.message}})),
        )
            .into_response()
    }
}

async fn health(State(st): State<Shared>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "models": [ktpcore::DET_MODEL, ktpcore::REC_MODEL],
        "limits": {"max_upload_bytes": st.opts.max_upload_bytes, "concurrency": st.opts.concurrency},
    }))
}

/// The image: multipart field `file` (as `curl -F file=@ktp.jpg`), or the raw request body.
async fn image_bytes(req: Request, st: &Shared) -> Result<Bytes, ApiError> {
    let is_multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("multipart/form-data"));
    let too_large = || {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "FILE_TOO_LARGE",
            format!("image is larger than {} bytes", st.opts.max_upload_bytes),
        )
    };
    let bad = || {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "INVALID_REQUEST",
            "send the image as multipart field `file` or as the request body",
        )
    };
    let data = if is_multipart {
        let mut mp = Multipart::from_request(req, &()).await.map_err(|_| bad())?;
        let mut found = None;
        while let Some(field) = mp.next_field().await.map_err(|e| {
            if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
                too_large()
            } else {
                bad()
            }
        })? {
            if field.name() == Some("file") {
                found = Some(field.bytes().await.map_err(|_| too_large())?);
            }
        }
        found.ok_or_else(bad)?
    } else {
        Bytes::from_request(req, &())
            .await
            .map_err(|_| too_large())?
    };
    if data.is_empty() {
        return Err(bad());
    }
    if data.len() > st.opts.max_upload_bytes {
        return Err(too_large());
    }
    Ok(data)
}

async fn read(State(st): State<Shared>, req: Request) -> Result<Response, ApiError> {
    let data = image_bytes(req, &st).await?;
    let _permit = st.permits.acquire().await.expect("semaphore closed");
    let st2 = st.clone();
    let ktp = tokio::task::spawn_blocking(move || st2.reader.read_bytes(&data))
        .await
        .map_err(|_| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL",
                "worker failed",
            )
        })??;
    Ok(Json(ktp).into_response())
}

async fn not_found() -> ApiError {
    ApiError::new(StatusCode::NOT_FOUND, "NOT_FOUND", "not found")
}

/// Method, path, status and latency. Never bodies.
async fn access_log(req: Request, next: Next) -> Response {
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let t = Instant::now();
    let resp = next.run(req).await;
    eprintln!(
        "{method} {path} {} {:.1}ms",
        resp.status().as_u16(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    resp
}

pub fn run(reader: Reader, opts: Options) -> std::process::ExitCode {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("tokio: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    rt.block_on(serve(reader, opts))
}

async fn serve(reader: Reader, opts: Options) -> std::process::ExitCode {
    let addr = opts.addr;
    // Multipart framing on top of the image itself.
    let body_limit = opts.max_upload_bytes + 64 * 1024;
    let state: Shared = Arc::new(AppState {
        reader,
        permits: Semaphore::new(opts.concurrency),
        opts,
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/ktp/read", post(read))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(body_limit))
        .layer(middleware::from_fn(access_log))
        .with_state(state);
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {addr}: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    eprintln!("listening on http://{addr}  (POST /ktp/read, GET /health)");
    let shutdown = async {
        let ctrl_c = tokio::signal::ctrl_c();
        #[cfg(unix)]
        let term = async {
            if let Ok(mut s) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                s.recv().await;
            }
        };
        #[cfg(not(unix))]
        let term = std::future::pending::<()>();
        tokio::select! { _ = ctrl_c => {}, _ = term => {} }
    };
    match axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
    {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("server error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

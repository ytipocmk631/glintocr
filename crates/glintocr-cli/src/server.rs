use anyhow::Result;
use axum::Router;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{get, post};
use base64::Engine as _;
use glintocr_core::{GlintOCR, LayoutMode, OcrConfig, OcrResult, OcrTimings};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{Mutex, mpsc, oneshot};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::info;

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const PLAYGROUND_HTML: &str = include_str!("playground.html");

struct InferenceJob {
    image_bytes: Vec<u8>,
    reply: oneshot::Sender<std::result::Result<OcrResult, String>>,
}

struct AppState {
    tx: mpsc::Sender<InferenceJob>,
    preset: String,
    workers: usize,
    vocab_size: usize,
    started_at: Instant,
}

struct ApiError(StatusCode, String);

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }
    fn internal(msg: impl Into<String>) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, msg.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(serde_json::json!({ "error": self.1 }))).into_response()
    }
}

#[derive(Deserialize)]
struct OcrQuery {
    mode: Option<String>,
}

#[derive(Deserialize)]
struct Base64OcrRequest {
    image: String,
    mode: Option<String>,
}

#[derive(Deserialize)]
struct BatchBase64OcrRequest {
    images: Vec<String>,
    mode: Option<String>,
}

/// OnnxOCR-compatible response enriched with per-stage GlintOCR timings.
#[derive(Serialize)]
struct OcrApiLine {
    text: String,
    confidence: f32,
    text_box_position: [[f32; 2]; 4],
    det_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    angle: Option<i32>,
}

#[derive(Serialize)]
struct OcrApiResponse {
    processing_time: f64,
    image_width: u32,
    image_height: u32,
    results: Vec<OcrApiLine>,
    full_text: String,
    timings: OcrTimings,
}

#[derive(Serialize)]
struct BatchApiResponse {
    count: usize,
    items: Vec<OcrApiResponse>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    engine: &'static str,
    preset: String,
    workers: usize,
    vocab_size: usize,
    uptime_secs: u64,
}

pub async fn run_server(
    host: String,
    port: u16,
    workers: usize,
    preset_label: String,
    config: OcrConfig,
) -> Result<()> {
    let workers = workers.max(1);
    let preset = preset_label;

    let (tx, rx) = mpsc::channel::<InferenceJob>(workers * 16);
    let shared_rx = Arc::new(Mutex::new(rx));

    let mut vocab_size = 0;
    for id in 0..workers {
        let mut engine = GlintOCR::new(config.clone())?;
        vocab_size = engine.vocab_size();
        let rx_clone = Arc::clone(&shared_rx);
        std::thread::Builder::new()
            .name(format!("glintocr-worker-{id}"))
            .spawn(move || {
                loop {
                    // Explicitly drop the receiver lock before running inference.
                    let job = { rx_clone.blocking_lock().blocking_recv() };
                    let Some(job) = job else { break };
                    let res = engine
                        .ocr_bytes(&job.image_bytes)
                        .map_err(|e| e.to_string());
                    let _ = job.reply.send(res);
                }
            })?;
    }

    let state = Arc::new(AppState {
        tx,
        preset: preset.clone(),
        workers,
        vocab_size,
        started_at: Instant::now(),
    });

    let app = Router::new()
        .route("/", get(|| async { Html(PLAYGROUND_HTML) }))
        .route("/health", get(health_handler))
        .route("/ocr", post(ocr_handler))
        .route("/ocr/batch", post(ocr_batch_handler))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    info!("GlintOCR server listening on http://{addr} (preset={preset}, workers={workers})");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            info!("Shutting down GlintOCR server...");
        })
        .await?;
    Ok(())
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        engine: "glintocr",
        preset: state.preset.clone(),
        workers: state.workers,
        vocab_size: state.vocab_size,
        uptime_secs: state.started_at.elapsed().as_secs(),
    })
}

async fn ocr_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<OcrQuery>,
    headers: HeaderMap,
    request: Request,
) -> std::result::Result<Json<OcrApiResponse>, ApiError> {
    let is_multipart = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"));

    let (image_bytes, req_mode) = if is_multipart {
        let mut multipart = Multipart::from_request(request, &state)
            .await
            .map_err(|_| ApiError::bad_request("Invalid multipart form data"))?;
        (extract_multipart_image(&mut multipart).await?, query.mode)
    } else {
        let body = axum::body::to_bytes(request.into_body(), MAX_BODY_BYTES)
            .await
            .map_err(|_| ApiError::bad_request("Failed to read request body"))?;
        let payload: Base64OcrRequest = serde_json::from_slice(&body).map_err(|_| {
            ApiError::bad_request("Expected JSON {\"image\": \"<base64>\"} or multipart/form-data")
        })?;
        (
            decode_base64_image(&payload.image)?,
            payload.mode.or(query.mode),
        )
    };

    let mode = parse_mode(req_mode.as_deref())?;
    let res = dispatch_job(&state, image_bytes).await?;
    Ok(Json(to_api_response(res, mode)))
}

async fn ocr_batch_handler(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<BatchBase64OcrRequest>,
) -> std::result::Result<Json<BatchApiResponse>, ApiError> {
    if payload.images.is_empty() {
        return Err(ApiError::bad_request("Empty images array"));
    }
    let mode = parse_mode(payload.mode.as_deref())?;

    let mut handles = Vec::with_capacity(payload.images.len());
    for raw in payload.images {
        let bytes = decode_base64_image(&raw)?;
        let st = Arc::clone(&state);
        handles.push(tokio::spawn(async move { dispatch_job(&st, bytes).await }));
    }

    let mut items = Vec::with_capacity(handles.len());
    for h in handles {
        let res = h
            .await
            .map_err(|e| ApiError::internal(format!("Worker join error: {e}")))??;
        items.push(to_api_response(res, mode));
    }

    Ok(Json(BatchApiResponse {
        count: items.len(),
        items,
    }))
}

async fn dispatch_job(
    state: &AppState,
    image_bytes: Vec<u8>,
) -> std::result::Result<OcrResult, ApiError> {
    let (reply_tx, reply_rx) = oneshot::channel();
    state
        .tx
        .send(InferenceJob {
            image_bytes,
            reply: reply_tx,
        })
        .await
        .map_err(|_| ApiError::internal("Worker pool unavailable"))?;

    reply_rx
        .await
        .map_err(|_| ApiError::internal("Worker dropped job"))?
        .map_err(ApiError::internal)
}

async fn extract_multipart_image(
    multipart: &mut Multipart,
) -> std::result::Result<Vec<u8>, ApiError> {
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(format!("Multipart read error: {e}")))?
    {
        if matches!(field.name(), Some("image" | "file")) || field.file_name().is_some() {
            let data = field
                .bytes()
                .await
                .map_err(|e| ApiError::bad_request(format!("Failed to read file: {e}")))?;
            return Ok(data.to_vec());
        }
    }
    Err(ApiError::bad_request(
        "No 'image' or 'file' field found in multipart payload",
    ))
}

fn decode_base64_image(raw: &str) -> std::result::Result<Vec<u8>, ApiError> {
    let trimmed = raw.trim();
    let b64 = match trimmed.find(',') {
        Some(idx) if trimmed[..idx].contains("base64") => &trimmed[idx + 1..],
        _ => trimmed,
    };
    base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| ApiError::bad_request(format!("Invalid base64 image: {e}")))
}

fn parse_mode(raw: Option<&str>) -> std::result::Result<LayoutMode, ApiError> {
    match raw {
        Some(s) => s.parse().map_err(ApiError::bad_request),
        None => Ok(LayoutMode::Raw),
    }
}

fn to_api_response(res: OcrResult, mode: LayoutMode) -> OcrApiResponse {
    let full_text = res.format_text(mode);
    let processing_time = res.timings.total_ms / 1000.0;
    let results = res
        .lines
        .into_iter()
        .map(|l| OcrApiLine {
            text: l.text,
            confidence: l.confidence,
            text_box_position: l.bbox,
            det_score: l.det_score,
            angle: l.angle,
        })
        .collect();
    OcrApiResponse {
        processing_time,
        image_width: res.image_width,
        image_height: res.image_height,
        results,
        full_text,
        timings: res.timings,
    }
}

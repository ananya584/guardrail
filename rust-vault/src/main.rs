//! Quamin Rust Vault — internal HTTP service for encrypted secret storage (API keys, tokens).
//! AES-256-GCM at rest with a 32-byte master key; SQLite persistence; Bearer service token auth.

mod vault_tls;

use vault_tls::maybe_vault_tls_config;

use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use axum::{
    extract::{Path, State},
    http::{header::AUTHORIZATION, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, put},
    Json, Router,
};
use constant_time_eq::constant_time_eq;
use rand::rngs::OsRng;
use rand::RngCore;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

#[derive(Clone)]
struct AppConfig {
    db_path: PathBuf,
    master_key: [u8; 32],
    service_token: String,
}

fn load_master_key() -> Result<[u8; 32], String> {
    let hex_str = env::var("VAULT_MASTER_KEY").map_err(|_| "VAULT_MASTER_KEY is required")?;
    let hex_str = hex_str.trim();
    if hex_str.len() != 64 {
        return Err("VAULT_MASTER_KEY must be exactly 64 hex characters (32 bytes)".into());
    }
    let bytes = hex::decode(hex_str).map_err(|_| "VAULT_MASTER_KEY must be valid hex".to_string())?;
    if bytes.len() != 32 {
        return Err("VAULT_MASTER_KEY must decode to exactly 32 bytes".into());
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&bytes);
    Ok(key)
}

fn validate_secret_id(id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > 256 {
        return Err("secret id length invalid".into());
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
    {
        return Err("secret id must be [A-Za-z0-9_.-]".into());
    }
    Ok(())
}

fn bearer_authorized(headers: &HeaderMap, expected_token: &str) -> bool {
    let Some(raw) = headers.get(AUTHORIZATION) else {
        return false;
    };
    let Ok(val) = raw.to_str() else {
        return false;
    };
    const PREFIX: &str = "Bearer ";
    if !val.starts_with(PREFIX) {
        return false;
    }
    let tok = val[PREFIX.len()..].trim();
    if tok.len() != expected_token.len() {
        return false;
    }
    constant_time_eq(tok.as_bytes(), expected_token.as_bytes())
}

fn init_schema(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS secrets (
            id TEXT PRIMARY KEY NOT NULL,
            nonce BLOB NOT NULL,
            ciphertext BLOB NOT NULL,
            updated_at INTEGER NOT NULL
        );
        "#,
    )?;
    Ok(())
}

fn encrypt_at_rest(key: &[u8; 32], plaintext: &[u8]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let mut nonce_bytes = [0u8; 12];
    OsRng.fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ciphertext = cipher
        .encrypt(nonce, plaintext)
        .map_err(|_| "encryption failed".to_string())?;
    Ok((nonce_bytes.to_vec(), ciphertext))
}

fn decrypt_at_rest(key: &[u8; 32], nonce: &[u8], ciphertext: &[u8]) -> Result<Vec<u8>, String> {
    if nonce.len() != 12 {
        return Err("invalid nonce".into());
    }
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let n = Nonce::from_slice(nonce);
    cipher
        .decrypt(n, ciphertext)
        .map_err(|_| "decryption failed (wrong key or corrupt data)".into())
}

fn open_db(path: &std::path::Path) -> Result<Connection, String> {
    let conn = Connection::open(path).map_err(|e| e.to_string())?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA busy_timeout=5000;
         PRAGMA synchronous=NORMAL;",
    )
    .map_err(|e| e.to_string())?;
    Ok(conn)
}

fn db_put(cfg: &AppConfig, id: &str, plaintext: &str) -> Result<(), String> {
    let (nonce, ct) = encrypt_at_rest(&cfg.master_key, plaintext.as_bytes())?;
    let conn = open_db(&cfg.db_path)?;
    init_schema(&conn).map_err(|e| e.to_string())?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    conn.execute(
        "INSERT INTO secrets (id, nonce, ciphertext, updated_at) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(id) DO UPDATE SET nonce=excluded.nonce, ciphertext=excluded.ciphertext, updated_at=excluded.updated_at",
        params![id, nonce, ct, now],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn db_get(cfg: &AppConfig, id: &str) -> Result<String, String> {
    let conn = open_db(&cfg.db_path)?;
    init_schema(&conn).map_err(|e| e.to_string())?;
    let mut stmt = conn
        .prepare("SELECT nonce, ciphertext FROM secrets WHERE id = ?1")
        .map_err(|e| e.to_string())?;
    let row = stmt.query_row(params![id], |r| {
        let nonce: Vec<u8> = r.get(0)?;
        let ciphertext: Vec<u8> = r.get(1)?;
        Ok((nonce, ciphertext))
    });
    match row {
        Ok((nonce, ct)) => {
            let pt = decrypt_at_rest(&cfg.master_key, &nonce, &ct)?;
            String::from_utf8(pt).map_err(|_| "stored secret is not valid UTF-8".into())
        }
        Err(rusqlite::Error::QueryReturnedNoRows) => Err("not found".into()),
        Err(e) => Err(e.to_string()),
    }
}

fn db_delete(cfg: &AppConfig, id: &str) -> Result<bool, String> {
    let conn = open_db(&cfg.db_path)?;
    init_schema(&conn).map_err(|e| e.to_string())?;
    let n = conn
        .execute("DELETE FROM secrets WHERE id = ?1", params![id])
        .map_err(|e| e.to_string())?;
    Ok(n > 0)
}

#[derive(Deserialize)]
struct PutBody {
    plaintext: String,
}

#[derive(Serialize)]
struct SecretResponse {
    plaintext: String,
}

async fn health() -> Json<serde_json::Value> {
    Json(json!({ "status": "ok", "service": "quamin-rust-vault" }))
}

fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({ "error": "unauthorized" })),
    )
        .into_response()
}

async fn put_secret(
    State(cfg): State<Arc<AppConfig>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<PutBody>,
) -> Response {
    if !bearer_authorized(&headers, &cfg.service_token) {
        return unauthorized();
    }
    if validate_secret_id(&id).is_err() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid secret id" })),
        )
            .into_response();
    }
    let c = cfg.clone();
    let plain = body.plaintext.clone();
    let id_clone = id.clone();
    match tokio::task::spawn_blocking(move || db_put(&c, &id_clone, &plain)).await {
        Ok(Ok(())) => (StatusCode::OK, Json(json!({ "ok": true, "id": id }))).into_response(),
        Ok(Err(e)) => {
            warn!(error = %e, "put_secret failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "task join failed" })),
        )
            .into_response(),
    }
}

async fn get_secret(
    State(cfg): State<Arc<AppConfig>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !bearer_authorized(&headers, &cfg.service_token) {
        return unauthorized();
    }
    if validate_secret_id(&id).is_err() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid secret id" })),
        )
            .into_response();
    }
    let c = cfg.clone();
    let id_clone = id.clone();
    match tokio::task::spawn_blocking(move || db_get(&c, &id_clone)).await {
        Ok(Ok(plaintext)) => (StatusCode::OK, Json(SecretResponse { plaintext })).into_response(),
        Ok(Err(e)) if e == "not found" => {
            (StatusCode::NOT_FOUND, Json(json!({ "error": "not found" }))).into_response()
        }
        Ok(Err(e)) => {
            warn!(error = %e, "get_secret failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "task join failed" })),
        )
            .into_response(),
    }
}

async fn delete_secret(
    State(cfg): State<Arc<AppConfig>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !bearer_authorized(&headers, &cfg.service_token) {
        return unauthorized();
    }
    if validate_secret_id(&id).is_err() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid secret id" })),
        )
            .into_response();
    }
    let c = cfg.clone();
    let id_clone = id.clone();
    match tokio::task::spawn_blocking(move || db_delete(&c, &id_clone)).await {
        Ok(Ok(true)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Ok(false)) => {
            (StatusCode::NOT_FOUND, Json(json!({ "error": "not found" }))).into_response()
        }
        Ok(Err(e)) => {
            warn!(error = %e, "delete_secret failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e })),
            )
                .into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "task join failed" })),
        )
            .into_response(),
    }
}

#[tokio::main]
async fn main() {
    if let Err(e) = run_vault().await {
        eprintln!("[vault] FATAL: {}", e);
        std::process::exit(1);
    }
}

async fn run_vault() -> Result<(), String> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let master_key = load_master_key()?;

    let service_token = env::var("VAULT_SERVICE_TOKEN").map_err(|_| "VAULT_SERVICE_TOKEN is required".to_string())?;
    if service_token.len() < 24 {
        return Err("VAULT_SERVICE_TOKEN must be at least 24 characters".to_string());
    }

    let db_path = env::var("VAULT_SQLITE_PATH").unwrap_or_else(|_| "./vault-data/vault.db".into());
    let db_path = PathBuf::from(db_path.trim());
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let cfg = Arc::new(AppConfig {
        db_path,
        master_key,
        service_token,
    });

    // Touch schema
    {
        let c = cfg.clone();
        tokio::task::spawn_blocking(move || {
            let conn = Connection::open(&c.db_path)?;
            conn.execute_batch(
                "PRAGMA journal_mode=WAL;
                 PRAGMA busy_timeout=5000;
                 PRAGMA synchronous=NORMAL;",
            )?;
            init_schema(&conn)?;
            Ok::<_, rusqlite::Error>(())
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e: rusqlite::Error| e.to_string())?;
    }

    let port: u16 = env::var("VAULT_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8091);

    let app = Router::new()
        .route("/health", get(health))
        .route(
            "/v1/secrets/{id}",
            put(put_secret).get(get_secret).delete(delete_secret),
        )
        .with_state(cfg);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    let tls_cfg = maybe_vault_tls_config()?;
    if let Some(config) = tls_cfg {
        info!("Quamin Rust Vault listening with TLS on {}", addr);
        axum_server::bind_rustls(addr, config)
            .serve(app.into_make_service())
            .await
            .map_err(|e| e.to_string())?;
        return Ok(());
    }

    info!("Quamin Rust Vault listening (HTTP) on {}", addr);
    let listener = TcpListener::bind(addr).await.map_err(|e| e.to_string())?;
    axum::serve(listener, app).await.map_err(|e| e.to_string())?;
    Ok(())
}

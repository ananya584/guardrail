//! Optional HTTPS / mTLS for the vault listener (`axum-server` + rustls).

use axum_server::tls_rustls::RustlsConfig;
use rustls::server::WebPkiClientVerifier;
use rustls::RootCertStore;
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use std::env;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

fn load_pem_certs(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let mut r = BufReader::new(f);
    rustls_pemfile::certs(&mut r)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())
}

fn load_pem_private_key(path: &Path) -> Result<PrivateKeyDer<'static>, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let mut r = BufReader::new(f);
    rustls_pemfile::private_key(&mut r)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "no private key found in PEM file".to_string())
}

/// When `VAULT_TLS_CERT_PATH` and `VAULT_TLS_KEY_PATH` are set, returns TLS config.
/// If `VAULT_TLS_CLIENT_CA_PATH` is set, requires valid client (mTLS) certificates issued under that CA.
pub fn maybe_vault_tls_config() -> Result<Option<RustlsConfig>, String> {
    let cert_path = env::var("VAULT_TLS_CERT_PATH").ok().and_then(|s| {
        let t = s.trim().to_string();
        (!t.is_empty()).then_some(t)
    });
    let key_path = env::var("VAULT_TLS_KEY_PATH").ok().and_then(|s| {
        let t = s.trim().to_string();
        (!t.is_empty()).then_some(t)
    });

    match (&cert_path, &key_path) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(
            "VAULT_TLS_CERT_PATH and VAULT_TLS_KEY_PATH must both be set for HTTPS".into(),
        ),
        (Some(cp), Some(kp)) => {
            let certs = load_pem_certs(Path::new(cp))?;
            let key = load_pem_private_key(Path::new(kp))?;

            let client_ca_path = env::var("VAULT_TLS_CLIENT_CA_PATH").ok().and_then(|s| {
                let t = s.trim().to_string();
                (!t.is_empty()).then_some(t)
            });

            let mut server_config = if let Some(ca) = client_ca_path {
                let ca_certs = load_pem_certs(Path::new(&ca))?;
                let mut roots = RootCertStore::empty();
                for c in ca_certs {
                    roots.add(c).map_err(|e| e.to_string())?;
                }
                let verifier = WebPkiClientVerifier::builder(Arc::new(roots))
                    .build()
                    .map_err(|e| e.to_string())?;
                ServerConfig::builder()
                    .with_client_cert_verifier(verifier)
                    .with_single_cert(certs, key)
            } else {
                ServerConfig::builder()
                    .with_no_client_auth()
                    .with_single_cert(certs, key)
            }
            .map_err(|e| e.to_string())?;

            server_config.alpn_protocols = vec![b"http/1.1".to_vec()];
            Ok(Some(RustlsConfig::from_config(Arc::new(server_config))))
        }
    }
}

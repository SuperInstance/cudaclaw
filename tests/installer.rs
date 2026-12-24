//! The installer's model client, against a server in this process: no key, no network, no GPU.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread::JoinHandle;

use cudaclaw::installer::hardware_probe::HardwareProber;
use cudaclaw::installer::llm::LlmClient;

/// Answers one request with `body` and returns what was asked.
fn serve_once(body: String) -> (String, JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut buffer = [0u8; 4096];
        loop {
            let n = stream.read(&mut buffer).unwrap();
            request.extend_from_slice(&buffer[..n]);
            let text = String::from_utf8_lossy(&request).to_string();
            if let Some((head, sent)) = text.split_once("\r\n\r\n") {
                let length: usize = head
                    .lines()
                    .find_map(|l| {
                        l.to_lowercase()
                            .strip_prefix("content-length:")
                            .map(|v| v.trim().parse().unwrap())
                    })
                    .unwrap_or(0);
                if sent.len() >= length {
                    break;
                }
            }
            assert!(n > 0, "the request ended early");
        }
        write!(
            stream,
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .unwrap();
        String::from_utf8(request).unwrap()
    });
    (url, server)
}

fn answer(content: &str) -> String {
    serde_json::json!({ "choices": [{ "message": { "content": content } }] }).to_string()
}

/// One test, because the client reads its settings from the environment, which tests share.
#[tokio::test]
async fn the_model_plan_is_read_and_checked() {
    let hardware = HardwareProber::new(0).probe();
    std::env::set_var("LLM_API_KEY", "test-key");
    std::env::set_var("LLM_MODEL_NAME", "test-model");
    std::env::set_var("NO_PROXY", "127.0.0.1");

    // A plan the hardware can run is returned, and the request says what it must.
    let (url, server) = serve_once(answer(
        r#"{"block_size":256,"warps_per_block":8,"unroll_factor":4}"#,
    ));
    std::env::set_var("LLM_BASE_URL", &url);
    let plan = LlmClient::new()
        .unwrap()
        .generate_optimization_plan(&hardware, "Recalculate a sheet")
        .await
        .unwrap();
    assert_eq!(
        (plan.block_size, plan.warps_per_block, plan.unroll_factor),
        (256, 8, 4)
    );
    let request = server.join().unwrap();
    assert!(request.starts_with("POST /chat/completions "));
    assert!(request
        .to_lowercase()
        .contains("authorization: bearer test-key"));
    assert!(request.contains("test-model") && request.contains("Recalculate a sheet"));
    assert!(request.contains(&hardware.gpu_name));

    // A block larger than the hardware allows is refused.
    let too_big = hardware.max_threads_per_block + 1;
    let (url, server) = serve_once(answer(&format!(
        r#"{{"block_size":{too_big},"warps_per_block":8,"unroll_factor":4}}"#
    )));
    std::env::set_var("LLM_BASE_URL", &url);
    let error = LlmClient::new()
        .unwrap()
        .generate_optimization_plan(&hardware, "x")
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("exceeds hardware limit"),
        "{error}"
    );
    server.join().unwrap();

    // Neither an answer with no choices nor one that is not JSON is a crash.
    for body in [
        r#"{"choices":[]}"#.to_string(),
        r#"{"error":"no such model"}"#.to_string(),
        answer("use 256 threads"),
    ] {
        let (url, server) = serve_once(body);
        std::env::set_var("LLM_BASE_URL", &url);
        assert!(LlmClient::new()
            .unwrap()
            .generate_optimization_plan(&hardware, "x")
            .await
            .is_err());
        server.join().unwrap();
    }
}

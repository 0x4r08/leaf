#include "engine/engine.h"
#include "format/model.h"
#include "os/oom.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace leaf;

namespace {

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

std::string unescape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '\\' || i + 1 >= s.size()) {
            out.push_back(s[i]);
            continue;
        }
        const char c = s[++i];
        switch (c) {
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case '\\': out.push_back('\\'); break;
            case '"': out.push_back('"'); break;
            case '/': out.push_back('/'); break;
            case 'u': {
                if (i + 4 < s.size()) {
                    const unsigned cp = unsigned(std::strtoul(s.substr(i + 1, 4).c_str(), nullptr, 16));
                    i += 4;
                    if (cp < 0x80) {
                        out.push_back(char(cp));
                    } else if (cp < 0x800) {
                        out.push_back(char(0xC0 | (cp >> 6)));
                        out.push_back(char(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(char(0xE0 | (cp >> 12)));
                        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(char(0x80 | (cp & 0x3F)));
                    }
                }
                break;
            }
            default: out.push_back(c); break;
        }
    }
    return out;
}

bool find_string(const std::string & body, const std::string & key, std::string & out) {
    const std::string pattern = "\"" + key + "\"";
    size_t p = body.find(pattern);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pattern.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || body[p] != '"') return false;
    ++p;
    std::string raw;
    bool esc = false;
    for (; p < body.size(); ++p) {
        const char c = body[p];
        if (esc) {
            raw.push_back('\\');
            raw.push_back(c);
            esc = false;
        } else if (c == '\\') {
            esc = true;
        } else if (c == '"') {
            out = unescape(raw);
            return true;
        } else {
            raw.push_back(c);
        }
    }
    return false;
}

bool find_number(const std::string & body, const std::string & key, double & out) {
    const std::string pattern = "\"" + key + "\"";
    size_t p = body.find(pattern);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pattern.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    char * end = nullptr;
    const double v = std::strtod(body.c_str() + p, &end);
    if (end == body.c_str() + p) return false;
    out = v;
    return true;
}

bool find_bool(const std::string & body, const std::string & key, bool & out) {
    const std::string pattern = "\"" + key + "\"";
    size_t p = body.find(pattern);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pattern.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (body.compare(p, 4, "true") == 0) { out = true; return true; }
    if (body.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

std::vector<std::string> collect_contents(const std::string & body) {
    std::vector<std::string> out;
    size_t p = 0;
    while ((p = body.find("\"content\"", p)) != std::string::npos) {
        std::string s;
        const size_t save = p;
        if (find_string(body.substr(p - 1), "content", s)) {
            out.push_back(s);
        }
        p = save + 9;
    }
    return out;
}

std::string chatml(const std::vector<std::string> & contents) {
    std::string out;
    for (const std::string & c : contents) {
        out += "<|im_start|>user\n" + c + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

int sample_token(const std::vector<float> & logits, float temperature, int top_k, float top_p,
                 std::mt19937 & rng) {
    if (temperature <= 0.0f) {
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const int k = std::max(1, std::min<int>(top_k, int(logits.size())));
    std::vector<int32_t> order(logits.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int32_t(i);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int32_t a, int32_t b) { return logits[size_t(a)] > logits[size_t(b)]; });
    std::vector<float> probs;
    probs.resize(size_t(k));
    float mx = logits[size_t(order[0])];
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[size_t(i)] = std::exp((logits[size_t(order[size_t(i)])] - mx) / temperature);
        sum += probs[size_t(i)];
    }
    for (int i = 0; i < k; ++i) probs[size_t(i)] /= sum;
    if (top_p < 1.0f) {
        float acc = 0.0f;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            acc += probs[size_t(i)];
            if (acc >= top_p) { cut = i + 1; break; }
        }
        probs.resize(size_t(cut));
        float s = 0.0f;
        for (float p : probs) s += p;
        for (float & p : probs) p /= s;
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return order[size_t(dist(rng))];
}

struct Server {
    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    engine::Config cfg;
    std::unique_ptr<format::Model> model;
    std::unique_ptr<engine::Engine> engine;
};

bool read_request(int fd, std::string & method, std::string & path, std::string & body) {
    std::string data;
    char buf[8192];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        data.append(buf, size_t(n));
        header_end = data.find("\r\n\r\n");
        if (data.size() > (1u << 20)) return false;
    }
    const std::string head = data.substr(0, header_end);
    const size_t sp1 = head.find(' ');
    const size_t sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = head.substr(0, sp1);
    path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    body = data.substr(header_end + 4);

    size_t content_length = 0;
    const size_t cl = head.find("Content-Length:");
    if (cl != std::string::npos) content_length = size_t(std::strtoul(head.c_str() + cl + 15, nullptr, 10));
    while (body.size() < content_length) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        body.append(buf, size_t(n));
    }
    return true;
}

void send_all(int fd, const std::string & s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n <= 0) return;
        off += size_t(n);
    }
}

void send_json(int fd, int code, const std::string & body) {
    char head[256];
    std::snprintf(head, sizeof(head),
                  "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                  "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                  code, code == 200 ? "OK" : "Error", body.size());
    send_all(fd, head);
    send_all(fd, body);
}

struct Generation {
    std::string text;
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

std::string generate(Server & srv, const std::string & prompt, int max_tokens, float temp,
                     int top_k, float top_p, bool stream, int fd) {
    srv.engine->reset();
    auto ids = srv.model->vocab().encode(prompt, false, true);
    if (ids.empty()) ids.push_back(srv.model->vocab().bos_id());

    std::atomic<bool> alive{true};
    std::thread keepalive;
    if (stream) {
        send_all(fd,
                 "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                 "Connection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n");
        keepalive = std::thread([&] {
            while (alive.load()) {
                std::this_thread::sleep_for(std::chrono::seconds(5));
                if (alive.load()) send_all(fd, ": keep-alive\n\n");
            }
        });
    }

    const int n_prompt = int(ids.size());
    srv.engine->prefill(ids.data(), n_prompt, 0);
    std::mt19937 rng(12345);
    std::string text;
    int produced = 0;
    int32_t next = sample_token(srv.engine->logits(), temp, top_k, top_p, rng);
    const int32_t eos = srv.model->vocab().eos_id();
    int pos = n_prompt;
    for (int i = 0; i < max_tokens && pos < srv.cfg.ctx; ++i) {
        if (next == eos) break;
        const std::string piece = srv.model->vocab().decode({next});
        text += piece;
        ++produced;
        if (stream) {
            std::string ev = "data: {\"choices\":[{\"delta\":{\"content\":\"" + json_escape(piece) +
                             "\"},\"index\":0,\"finish_reason\":null}]}\n\n";
            send_all(fd, ev);
        }
        srv.engine->eval(next, pos++);
        next = sample_token(srv.engine->logits(), temp, top_k, top_p, rng);
    }

    if (stream) {
        alive.store(false);
        if (keepalive.joinable()) keepalive.join();
        send_all(fd, "data: {\"choices\":[{\"delta\":{},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n");
        send_all(fd, "data: [DONE]\n\n");
        return {};
    }
    char usage[256];
    std::snprintf(usage, sizeof(usage),
                  ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}",
                  n_prompt, produced, n_prompt + produced);
    return usage;
}

}  // namespace

int main(int argc, char ** argv) {
    os::install_oom_guard(argc, argv);
    std::signal(SIGPIPE, SIG_IGN);

    Server srv;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) std::exit(2);
            return argv[++i];
        };
        if (a == "-m" || a == "--model") srv.model_path = next();
        else if (a == "--host") srv.host = next();
        else if (a == "--port") srv.port = std::atoi(next().c_str());
        else if (a == "-c" || a == "--ctx") srv.cfg.ctx = std::atoi(next().c_str());
        else if (a == "-t" || a == "--threads") srv.cfg.threads = std::atoi(next().c_str());
        else if (a == "--expert-cache-mb") srv.cfg.expert_cache_mb = std::atoi(next().c_str());
        else if (a == "--no-expert-cache") srv.cfg.expert_cache_mb = 0;
        else if (a == "--no-gpu") srv.cfg.gpu = false;
        else if (a == "--gpu") srv.cfg.gpu = true;
        else if (a == "--gpu-decode") srv.cfg.gpu_decode = 1;
        else if (a == "--gpu-attn") srv.cfg.gpu_attn = true;
        else if (a == "--vram-expert-cache-mb") srv.cfg.vram_expert_cache_mb = std::atoi(next().c_str());
        else if (a == "--no-oom-sacrifice") { /* stripped earlier */ }
        else if (a == "-h" || a == "--help") {
            std::printf("usage: leaf-server -m MODEL [--host H] [--port P] [-c N] [-t N]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (srv.model_path.empty()) {
        std::fprintf(stderr, "usage: leaf-server -m MODEL\n");
        return 2;
    }
    if (srv.cfg.threads <= 0) srv.cfg.threads = os::default_thread_count();

    std::string error;
    srv.model = format::Model::open(srv.model_path, error);
    if (!srv.model) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    srv.engine = engine::Engine::create(*srv.model, srv.cfg, error);
    if (!srv.engine) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }

    const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) {
        std::perror("socket");
        return 1;
    }
    int one = 1;
    ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(srv.port));
    addr.sin_addr.s_addr = srv.host == "0.0.0.0" ? INADDR_ANY : ::inet_addr(srv.host.c_str());
    if (::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        return 1;
    }
    ::listen(listener, 16);
    std::printf("leaf-server listening on http://%s:%d\n", srv.host.c_str(), srv.port);
    std::fflush(stdout);

    for (;;) {
        const int fd = ::accept(listener, nullptr, nullptr);
        if (fd < 0) continue;
        std::string method, path, body;
        if (!read_request(fd, method, path, body)) {
            ::close(fd);
            continue;
        }
        if (method == "GET" && (path == "/health" || path == "/v1/health")) {
            send_json(fd, 200, "{\"status\":\"ok\"}");
        } else if (method == "GET" && path == "/v1/models") {
            send_json(fd, 200,
                      "{\"object\":\"list\",\"data\":[{\"id\":\"leaf\",\"object\":\"model\","
                      "\"owned_by\":\"leaf\"}]}");
        } else if (method == "POST" && path == "/v1/completions") {
            std::string prompt;
            if (!find_string(body, "prompt", prompt)) prompt = "";
            double max_tokens = 64, temp = 0.0, top_p = 0.95, top_k = 40;
            find_number(body, "max_tokens", max_tokens);
            find_number(body, "n_predict", max_tokens);
            find_number(body, "temperature", temp);
            find_number(body, "top_p", top_p);
            find_number(body, "top_k", top_k);
            bool stream = false;
            find_bool(body, "stream", stream);
            if (stream) {
                generate(srv, prompt, int(max_tokens), float(temp), int(top_k), float(top_p), true, fd);
            } else {
                // Generate first so usage is known, then emit one response.
                srv.engine->reset();
                auto ids = srv.model->vocab().encode(prompt, false, true);
                if (ids.empty()) ids.push_back(srv.model->vocab().bos_id());
                const int n_prompt = int(ids.size());
                srv.engine->prefill(ids.data(), n_prompt, 0);
                std::mt19937 rng(12345);
                std::string text;
                int32_t next = sample_token(srv.engine->logits(), float(temp), int(top_k), float(top_p), rng);
                const int32_t eos = srv.model->vocab().eos_id();
                int pos = n_prompt;
                int produced = 0;
                for (int i = 0; i < int(max_tokens) && pos < srv.cfg.ctx; ++i) {
                    if (next == eos) break;
                    text += srv.model->vocab().decode({next});
                    ++produced;
                    srv.engine->eval(next, pos++);
                    next = sample_token(srv.engine->logits(), float(temp), int(top_k), float(top_p), rng);
                }
                const std::string json =
                    "{\"id\":\"leaf\",\"object\":\"text_completion\",\"created\":0,\"model\":\"leaf\","
                    "\"choices\":[{\"text\":\"" + json_escape(text) +
                    "\",\"index\":0,\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" +
                    std::to_string(n_prompt) + ",\"completion_tokens\":" + std::to_string(produced) +
                    ",\"total_tokens\":" + std::to_string(n_prompt + produced) + "}}";
                send_json(fd, 200, json);
            }
        } else if (method == "POST" && path == "/v1/chat/completions") {
            const auto contents = collect_contents(body);
            const std::string prompt = chatml(contents);
            double max_tokens = 64, temp = 0.0, top_p = 0.95, top_k = 40;
            find_number(body, "max_tokens", max_tokens);
            find_number(body, "temperature", temp);
            find_number(body, "top_p", top_p);
            find_number(body, "top_k", top_k);
            bool stream = false;
            find_bool(body, "stream", stream);
            if (stream) {
                generate(srv, prompt, int(max_tokens), float(temp), int(top_k), float(top_p), true, fd);
            } else {
                srv.engine->reset();
                auto ids = srv.model->vocab().encode(prompt, false, true);
                const int n_prompt = int(ids.size());
                srv.engine->prefill(ids.data(), n_prompt, 0);
                std::mt19937 rng(12345);
                std::string text;
                int32_t next = sample_token(srv.engine->logits(), float(temp), int(top_k), float(top_p), rng);
                const int32_t eos = srv.model->vocab().eos_id();
                int pos = n_prompt;
                int produced = 0;
                for (int i = 0; i < int(max_tokens) && pos < srv.cfg.ctx; ++i) {
                    if (next == eos) break;
                    text += srv.model->vocab().decode({next});
                    ++produced;
                    srv.engine->eval(next, pos++);
                    next = sample_token(srv.engine->logits(), float(temp), int(top_k), float(top_p), rng);
                }
                const std::string json =
                    "{\"id\":\"leaf\",\"object\":\"chat.completion\",\"created\":0,\"model\":\"leaf\","
                    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                    json_escape(text) + "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" +
                    std::to_string(n_prompt) + ",\"completion_tokens\":" + std::to_string(produced) +
                    ",\"total_tokens\":" + std::to_string(n_prompt + produced) + "}}";
                send_json(fd, 200, json);
            }
        } else if (method == "OPTIONS") {
            send_json(fd, 200, "{}");
        } else {
            send_json(fd, 404, "{\"error\":\"not found\"}");
        }
        ::close(fd);
    }
}

using HuiYi.Speech;

namespace HuiYi;

/// One turn handed to the built-in model: role "system" | "user", plain text, and at most one image.
public sealed record LocalLlmMessage(string Role, string Text, byte[]? Image = null, string? ImageMime = null);

/// Runs a chat model inside the app process (no HTTP, no key). Android implements this over llama.cpp
/// (`libhuiyi_llm.so`); desktops leave it unset and use Ollama or a cloud service instead.
public interface ILocalLlmEngine
{
    /// True when the model's files are on disk and the native library can run them.
    bool IsReady(string model);
    /// One chat completion; returns the assistant reply as plain text.
    Task<string> CompleteAsync(string model, IReadOnlyList<LocalLlmMessage> messages, CancellationToken ct);
}

/// The built-in offline AI service: a small multimodal GGUF model (Qwen3-VL-2B, ~1.55 GB) that runs on
/// the phone itself, so notes, clean copy and screenshot OCR need neither a key nor a network.
public static class LocalLlm
{
    public const string PresetId = "local";
    public const string Qwen3Vl2B = "qwen3vl-2b";
    public static readonly string[] Models = [Qwen3Vl2B];
    public static ILocalLlmEngine? Engine { get; set; }
    public static bool Available => Engine != null;
    /// True when this platform can run models in-process and `model` is downloaded and ready.
    public static bool IsReady(string? model) => Engine is { } engine && !string.IsNullOrWhiteSpace(model) && engine.IsReady(model);
    /// Short name for the model picker.
    public static string DisplayName(string? model) => model == Qwen3Vl2B ? "Qwen3-VL-2B（本机）" : (model ?? "");
}

/// The built-in model's files: llama.cpp GGUF weights plus the vision projector (mmproj) for screenshots.
/// Downloaded on demand, never bundled, each checked against a pinned SHA-256 before use.
public sealed class LocalModelStore
{
    private const string Qwen3VlRepo = "Qwen/Qwen3-VL-2B-Instruct-GGUF";

    public static readonly ModelStore.ModelFile[] Qwen3Vl2BFiles =
    [
        new("Qwen3VL-2B-Instruct-Q4_K_M.gguf",
            [$"https://huggingface.co/{Qwen3VlRepo}/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf",
             $"https://www.modelscope.cn/models/{Qwen3VlRepo}/resolve/master/Qwen3VL-2B-Instruct-Q4_K_M.gguf"],
            1_107_409_952, "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae"),
        new("mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
            [$"https://huggingface.co/{Qwen3VlRepo}/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
             $"https://www.modelscope.cn/models/{Qwen3VlRepo}/resolve/master/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"],
            445_053_216, "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82"),
    ];

    public string Root { get; }
    public bool PreferChinaMirror { get; set; } = true;
    public LocalModelStore(string? root = null) => Root = Path.Combine(root ?? Paths.Models, "local");

    public static IReadOnlyList<ModelStore.ModelFile> FilesOf(string model) =>
        model == LocalLlm.Qwen3Vl2B ? Qwen3Vl2BFiles : [];

    public string PathOf(string relative) => Path.Combine(Root, relative.Replace('/', Path.DirectorySeparatorChar));
    /// The GGUF the native engine loads.
    public string ModelPath(string model) => PathOf(FilesOf(model)[0].RelativePath);
    /// The vision projector (mmproj) that lets the model read meeting screenshots.
    public string MmprojPath(string model) => PathOf(FilesOf(model)[1].RelativePath);
    public long TotalBytes(string model) => FilesOf(model).Sum(f => f.Size);

    public bool IsReady(string model) =>
        FilesOf(model) is { Count: > 0 } files && files.All(f =>
            new FileInfo(PathOf(f.RelativePath)) is { Exists: true } info
            && f.Fits(info.Length)
            && File.Exists(PathOf(f.RelativePath) + ".ok"));

    /// Downloads what is missing. `progress` gets (bytes done, bytes total).
    public Task Download(string model, IProgress<(long Done, long Total)>? progress, CancellationToken ct, bool? preferChinaMirror = null) =>
        ModelStore.DownloadFilesTo(Root, FilesOf(model), progress, ct, preferChinaMirror ?? PreferChinaMirror);

    public void Delete(string model)
    {
        foreach (var f in FilesOf(model))
        {
            var path = PathOf(f.RelativePath);
            foreach (var p in new[] { path, path + ".ok", path + ".part" })
                try { if (File.Exists(p)) File.Delete(p); } catch { }
        }
    }
}

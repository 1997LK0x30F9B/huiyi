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

/// The built-in offline AI service: the newest small multimodal model that llama.cpp can run on a phone
/// (Gemma 4 E2B, April 2026, Apache-2.0, text + images + audio input), so notes, clean copy and
/// screenshot OCR need neither a key nor a network.
public static class LocalLlm
{
    public const string PresetId = "local";
    /// The newest ≤3B multimodal model with ready GGUF and mmproj files.
    public const string Gemma4E2B = "gemma4-e2b";
    public static readonly string[] Models = [Gemma4E2B];
    public static ILocalLlmEngine? Engine { get; set; }
    public static bool Available => Engine != null;
    /// True when this platform can run models in-process and `model` is downloaded and ready.
    public static bool IsReady(string? model) => Engine is { } engine && !string.IsNullOrWhiteSpace(model) && engine.IsReady(model);
    /// Short name for the model picker.
    public static string DisplayName(string? model) => model == Gemma4E2B ? "Gemma 4 E2B（本机）" : (model ?? "");
}

/// The built-in model's files: llama.cpp GGUF weights plus the vision projector (mmproj) for screenshots.
/// Downloaded on demand, never bundled, each checked against a pinned SHA-256 before use.
public sealed class LocalModelStore
{
    private const string Gemma4E2BRepo = "unsloth/gemma-4-E2B-it-GGUF";

    public static readonly ModelStore.ModelFile[] Gemma4E2BFiles =
    [
        new("gemma-4-E2B-it-Q4_K_M.gguf",
            [$"https://huggingface.co/{Gemma4E2BRepo}/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
             $"https://www.modelscope.cn/models/{Gemma4E2BRepo}/resolve/master/gemma-4-E2B-it-Q4_K_M.gguf"],
            3_106_738_272, "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"),
        new("mmproj-F16.gguf",
            [$"https://huggingface.co/{Gemma4E2BRepo}/resolve/main/mmproj-F16.gguf",
             $"https://www.modelscope.cn/models/{Gemma4E2BRepo}/resolve/master/mmproj-F16.gguf"],
            985_654_080, "140be8d7849741f88c50757d529b84373ee8e27052cc2236855b537f4a8215fa"),
    ];

    public string Root { get; }
    public bool PreferChinaMirror { get; set; } = true;
    public LocalModelStore(string? root = null) => Root = Path.Combine(root ?? Paths.Models, "local");

    public static IReadOnlyList<ModelStore.ModelFile> FilesOf(string model) =>
        model == LocalLlm.Gemma4E2B ? Gemma4E2BFiles : [];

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

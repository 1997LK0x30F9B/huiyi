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

/// The built-in offline AI service: a small multimodal model that fits a phone's memory and runs in
/// llama.cpp. Qwen3.5 native multimodal (2026-03) comes in 0.8B and 2B; the weights ship as GGUF plus a
/// vision projector (mmproj), so notes, clean copy and screenshot OCR need neither a key nor a network.
public static class LocalLlm
{
    public const string PresetId = "local";
    /// 2B: the default — the best notes that still fit a phone (weights ~1.3 GB, mmproj ~0.7 GB).
    public const string Qwen35Medium = "qwen3.5-2b";
    /// The id used for weights copied into the app folder by hand (no download).
    public const string SideLoaded = "LFM3-VL-2B";
    /// 0.8B: the light fallback where memory is tight (weights ~0.5 GB, mmproj ~0.2 GB).
    public const string Qwen35Small = "qwen3.5-0.8b";
    public static readonly string[] Models = [Qwen35Medium, Qwen35Small];
    /// Run the model on the GPU when the platform has a working backend (Vulkan on Android); falls back to CPU.
    public static bool UseGpu { get; set; } = true;
    public static ILocalLlmEngine? Engine { get; set; }
    public static bool Available => Engine != null;
    /// True when this platform can run models in-process and `model` is downloaded and ready.
    public static bool IsReady(string? model) => Engine is { } engine && !string.IsNullOrWhiteSpace(model) && engine.IsReady(model);
    /// Short name for the model picker.
    public static string DisplayName(string? model) => model switch
    {
        Qwen35Small => "Qwen3.5-0.8B（本机）",
        Qwen35Medium => "Qwen3.5-2B（本机）",
        _ => model ?? "",
    };
}

/// The built-in model's files: llama.cpp GGUF weights plus the vision projector (mmproj) for screenshots.
/// Downloaded on demand, never bundled, each checked against a pinned SHA-256 before use.
public sealed class LocalModelStore
{
    public static readonly ModelStore.ModelFile[] Qwen35SmallFiles =
    [
        new("Qwen3.5-0.8B-Q4_K_M.gguf",
            ["https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
             "https://www.modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF/resolve/master/Qwen3.5-0.8B-Q4_K_M.gguf"],
            532_517_120, "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"),
        new("mmproj-F16.gguf",
            ["https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-F16.gguf",
             "https://www.modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF/resolve/master/mmproj-F16.gguf"],
            204_987_232, "56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453"),
    ];

    public static readonly ModelStore.ModelFile[] Qwen35MediumFiles =
    [
        new("Qwen3.5-2B-Q4_K_M.gguf",
            ["https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
             "https://www.modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF/resolve/master/Qwen3.5-2B-Q4_K_M.gguf"],
            1_280_835_840, "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"),
        new("mmproj-F16.gguf",
            ["https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
             "https://www.modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF/resolve/master/mmproj-F16.gguf"],
            668_227_264, "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7"),
    ];

    public string Root { get; }
    public bool PreferChinaMirror { get; set; } = true;
    /// Each model has its own folder: both publish a file called `mmproj-F16.gguf`.
    public LocalModelStore(string? root = null, string? sideLoadRoot = null)
    {
        Root = Path.Combine(root ?? Paths.Models, "local");
        SideLoadRoot = sideLoadRoot;
    }
    /// Where hand-copied weights are looked for (the app external files dir, reachable over USB).
    public string? SideLoadRoot { get; }

    public static IReadOnlyList<ModelStore.ModelFile> FilesOf(string model) => model switch
    {
        LocalLlm.Qwen35Small => Qwen35SmallFiles,
        LocalLlm.Qwen35Medium => Qwen35MediumFiles,
        _ => [],
    };

    public string PathOf(string model, string relative) =>
        Path.Combine(Root, model, relative.Replace('/', Path.DirectorySeparatorChar));

    private const string MainFile = "LFM3-VL-2B-Q4_K_M.gguf";
    private const string VisionFile = "mmproj-LFM3-VL-2B-Q8_0.gguf";
    public string ModelPath(string model) => model == LocalLlm.SideLoaded
        ? Path.Combine(SideLoadRoot!, MainFile) : PathOf(model, FilesOf(model)[0].RelativePath);
    public string MmprojPath(string model) => model == LocalLlm.SideLoaded
        ? Path.Combine(SideLoadRoot!, VisionFile) : PathOf(model, FilesOf(model)[1].RelativePath);
    public long TotalBytes(string model) => model == LocalLlm.SideLoaded ? 1302659680L : FilesOf(model).Sum(f => f.Size);
    public bool IsReady(string model) => model == LocalLlm.SideLoaded
        ? SideLoadRoot != null && new FileInfo(ModelPath(model)) is { Exists: true, Length: 1099627808 }
            && new FileInfo(MmprojPath(model)) is { Exists: true, Length: 203031872 }
        : FilesOf(model) is { Count: > 0 } files && files.All(f =>
            new FileInfo(PathOf(model, f.RelativePath)) is { Exists: true } info
            && f.Fits(info.Length) && File.Exists(PathOf(model, f.RelativePath) + ".ok"));

    /// Downloads what is missing into the model's own folder. `progress` gets (bytes done, bytes total).
    public Task Download(string model, IProgress<(long Done, long Total)>? progress, CancellationToken ct, bool? preferChinaMirror = null) =>
        ModelStore.DownloadFilesTo(Path.Combine(Root, model), FilesOf(model), progress, ct, preferChinaMirror ?? PreferChinaMirror);

    public void Delete(string model)
    {
        foreach (var f in FilesOf(model))
        {
            var path = PathOf(model, f.RelativePath);
            foreach (var p in new[] { path, path + ".ok", path + ".part" })
                try { if (File.Exists(p)) File.Delete(p); } catch { }
        }
    }
}

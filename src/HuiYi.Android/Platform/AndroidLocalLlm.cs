using System.Runtime.InteropServices;
using System.Text;
using HuiYi.Speech;

namespace HuiYi.App.Platform;

/// Runs the built-in GGUF model inside the app through llama.cpp (`libhuiyi_llm.so`, built by
/// scripts/build-android-llm.sh). One model stays loaded; chats run one at a time on a worker thread.
internal sealed class AndroidLocalLlm : ILocalLlmEngine, IDisposable
{
    private const string Lib = "huiyi_llm";
    private const int MaxTokens = 2048;

    private readonly LocalModelStore store;
    private readonly SemaphoreSlim gate = new(1, 1);
    private readonly object handleGate = new();
    private IntPtr handle;
    private string? loadedKey;
    private bool nativeMissing;

    public AndroidLocalLlm(LocalModelStore store) => this.store = store;

    public bool IsReady(string model) => !nativeMissing && store.IsReady(model);

    /// What this phone can actually accelerate with, for the debug log: SoC and the llama.cpp backend.
    public static string DescribeAccelerator()
    {
        var soc = OperatingSystem.IsAndroidVersionAtLeast(31)
            ? $"{Android.OS.Build.SOC_MANUFACTURER}/{Android.OS.Build.SOC_MODEL}"
            : Android.OS.Build.Hardware;
        string backend;
        try { backend = Marshal.PtrToStringUTF8(Native.huiyi_llm_backend()) ?? "cpu"; }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException) { backend = "native-missing"; }
        return $"soc={soc} hw={Android.OS.Build.Hardware} backend={backend}";
    }

    public async Task<string> CompleteAsync(string model, IReadOnlyList<LocalLlmMessage> messages, CancellationToken ct)
    {
        if (!IsReady(model) || messages.Count == 0)
            throw new InvalidOperationException("本机模型还没准备好，请先下载本机 AI 模型");
        // One request at a time: the loaded context decodes on a single thread.
        await gate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Chat(model, messages, ct), ct).ConfigureAwait(false);
        }
        finally
        {
            gate.Release();
        }
    }

    private string Chat(string model, IReadOnlyList<LocalLlmMessage> messages, CancellationToken ct)
    {
        var imagePath = WriteImage(messages);
        var h = EnsureLoaded(model);
        try
        {
            var roles = messages.Select(m => m.Role).ToArray();
            var contents = messages.Select(m => m.Text).ToArray();
            var rolePtrs = AllocUtf8(roles);
            var contentPtrs = AllocUtf8(contents);
            var error = Marshal.AllocHGlobal(512);
            var reply = new StringBuilder();
            TokenCallback callback = (piecePtr, _) =>
            {
                if (piecePtr == IntPtr.Zero) return;
                var piece = Marshal.PtrToStringUTF8(piecePtr);
                if (!string.IsNullOrEmpty(piece)) reply.Append(piece);
            };
            // The native loop checks this flag between tokens, so cancelling does not wait for the reply.
            using var registration = ct.Register(() => { try { Native.huiyi_llm_cancel(h); } catch { } });
            try
            {
                Marshal.WriteByte(error, 0);
                var rc = Native.huiyi_llm_chat(h, rolePtrs, contentPtrs, messages.Count,
                    imagePath, MaxTokens, callback, IntPtr.Zero, error, 512);
                if (rc != 0)
                {
                    var detail = Marshal.PtrToStringUTF8(error);
                    throw new InvalidOperationException(string.IsNullOrWhiteSpace(detail)
                        ? "本机模型推理失败"
                        : detail.Trim());
                }
            }
            finally
            {
                Marshal.FreeHGlobal(error);
                FreeUtf8(rolePtrs);
                FreeUtf8(contentPtrs);
                GC.KeepAlive(callback);
                TryDelete(imagePath);
            }
            ct.ThrowIfCancellationRequested();
            return reply.ToString().Trim();
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // A failed turn must not poison the next one: drop the context so it is rebuilt cleanly.
            CloseHandle();
            throw;
        }
    }

    private IntPtr EnsureLoaded(string model)
    {
        var modelPath = store.ModelPath(model);
        var mmprojPath = store.MmprojPath(model);
        var key = modelPath + "|" + mmprojPath;
        lock (handleGate)
        {
            if (handle != IntPtr.Zero && loadedKey == key) return handle;
            CloseHandleLocked();
            var error = Marshal.AllocHGlobal(512);
            try
            {
                Marshal.WriteByte(error, 0);
                var threads = Math.Clamp(Environment.ProcessorCount / 2, 2, 4);
                // All layers on the GPU when one is available (llama.cpp keeps what does not fit on the CPU);
                // `LocalLlm.UseGpu` off forces the CPU-only path.
                var gpuLayers = LocalLlm.UseGpu ? 99 : 0;
                handle = Native.huiyi_llm_open(modelPath, mmprojPath, 4096, threads, gpuLayers, error, 512);
                if (handle == IntPtr.Zero)
                {
                    var detail = Marshal.PtrToStringUTF8(error);
                    throw new InvalidOperationException(string.IsNullOrWhiteSpace(detail)
                        ? "本机模型加载失败"
                        : detail.Trim());
                }
                loadedKey = key;
                Log.Debug($"local llm: loaded {Path.GetFileName(modelPath)}");
                return handle;
            }
            catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
            {
                nativeMissing = true;
                throw new InvalidOperationException("本机模型组件缺失：这个安装包没有带 llama.cpp 原生库");
            }
            finally
            {
                Marshal.FreeHGlobal(error);
            }
        }
    }

    /// The engine takes a file path for the image; the message carries bytes (a screenshot data URL).
    private static string? WriteImage(IReadOnlyList<LocalLlmMessage> messages)
    {
        var image = messages.LastOrDefault(m => m.Image is { Length: > 0 });
        if (image?.Image is not { } bytes) return null;
        var extension = image.ImageMime switch
        {
            "image/jpeg" or "image/jpg" => ".jpg",
            "image/webp" => ".webp",
            _ => ".png",
        };
        var path = Path.Combine(Path.GetTempPath(), $"huiyi-llm-{Guid.NewGuid():N}{extension}");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static void TryDelete(string? path)
    {
        if (path == null) return;
        try { if (File.Exists(path)) File.Delete(path); } catch { }
    }

    private static IntPtr[] AllocUtf8(IReadOnlyList<string> values)
    {
        var pointers = new IntPtr[values.Count];
        for (var i = 0; i < values.Count; i++) pointers[i] = Marshal.StringToCoTaskMemUTF8(values[i] ?? "");
        return pointers;
    }

    private static void FreeUtf8(IntPtr[] pointers)
    {
        foreach (var p in pointers) Marshal.FreeCoTaskMem(p);
    }

    private void CloseHandle()
    {
        lock (handleGate) CloseHandleLocked();
    }

    private void CloseHandleLocked()
    {
        if (handle == IntPtr.Zero) return;
        try { Native.huiyi_llm_close(handle); } catch { }
        handle = IntPtr.Zero;
        loadedKey = null;
    }

    public void Dispose()
    {
        CloseHandle();
        gate.Dispose();
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void TokenCallback(IntPtr piece, IntPtr user);

    private static class Native
    {
        [DllImport(Lib, EntryPoint = "huiyi_llm_open", CallingConvention = CallingConvention.Cdecl)]
        internal static extern IntPtr huiyi_llm_open(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string mmprojPath,
            int nCtx, int nThreads, int nGpuLayers, IntPtr error, int errorLength);

        [DllImport(Lib, EntryPoint = "huiyi_llm_close", CallingConvention = CallingConvention.Cdecl)]
        internal static extern void huiyi_llm_close(IntPtr handle);

        [DllImport(Lib, EntryPoint = "huiyi_llm_chat", CallingConvention = CallingConvention.Cdecl)]
        internal static extern int huiyi_llm_chat(
            IntPtr handle, IntPtr[] roles, IntPtr[] contents, int messageCount,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string? imagePath, int maxTokens,
            TokenCallback callback, IntPtr user, IntPtr error, int errorLength);

        [DllImport(Lib, EntryPoint = "huiyi_llm_cancel", CallingConvention = CallingConvention.Cdecl)]
        internal static extern void huiyi_llm_cancel(IntPtr handle);

        [DllImport(Lib, EntryPoint = "huiyi_llm_backend", CallingConvention = CallingConvention.Cdecl)]
        internal static extern IntPtr huiyi_llm_backend();
    }
}

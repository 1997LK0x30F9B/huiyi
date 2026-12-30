using Android.App;
using Android.Content;
using Android.Runtime;
using HuiYi.App.Core;
using HuiYi.App.Platform;
using HuiYi.Localization;

namespace HuiYi.App;

[Application(Name = "io.github.lk0x30f9.huiyi.HuiYiApplication")]
public sealed class HuiYiApplication : Application
{
    public static AndroidAppModel CurrentModel { get; private set; } = null!;

    public HuiYiApplication(IntPtr javaReference, JniHandleOwnership transfer)
        : base(javaReference, transfer)
    {
    }

    public override void OnCreate()
    {
        base.OnCreate();

        Log.Echo = line => Android.Util.Log.Info("HuiYi", line);
        AndroidEnvironment.UnhandledExceptionRaiser += (_, args) =>
        {
            Log.Debug($"app: unhandled android exception ({args.Exception.GetType().Name})");
        };
        AppDomain.CurrentDomain.UnhandledException += (_, args) =>
        {
            var typeName = args.ExceptionObject?.GetType().Name ?? "Unknown";
            Log.Debug($"app: unhandled domain exception ({typeName})");
        };
        TaskScheduler.UnobservedTaskException += (_, args) =>
        {
            Log.Debug($"app: unobserved task exception ({args.Exception.GetType().Name})");
            args.SetObserved();
        };

        AndroidPaths.Init(this);
        AIKey.Backend = new AndroidKeyStore();
        // The built-in offline AI service (llama.cpp over libhuiyi_llm.so); unavailable without that .so.
        // Hand-copied weights live in the app's external files dir (readable over USB, no storage permission).
        var externalFiles = GetExternalFilesDir(null)?.AbsolutePath;
        LocalLlm.Engine = new AndroidLocalLlm(new LocalModelStore(sideLoadRoot: externalFiles == null ? null : Path.Combine(externalFiles, "local-llm")));
        Log.Debug($"local llm: {AndroidLocalLlm.DescribeAccelerator()}");
        CurrentModel = new AndroidAppModel();
        UI.AppColors.ApplyAppTheme(CurrentModel.Settings.Theme);
        CurrentModel.IsBackgroundServiceBusy = () => MeetingForegroundService.IsBusy;
        CurrentModel.OnStartMeetingRequested = ctx =>
        {
            MeetingForegroundService.StartRecording(ctx);
            return Task.CompletedTask;
        };
        CurrentModel.OnStopMeetingRequested = MeetingForegroundService.RequestStopRecording;
        FloatingSubtitleOverlay.Attach(this, CurrentModel);
        CurrentModel.StateChanged += () => QuickRecordWidgetProvider.RefreshAll(this, CurrentModel.IsListening);
        L.Changed += () => QuickRecordWidgetProvider.RefreshAll(this, CurrentModel.IsListening);
        QuickRecordWidgetProvider.RefreshAll(this, CurrentModel.IsListening);
        Log.Debug("app: android started");
    }

    public override void OnTrimMemory([GeneratedEnum] TrimMemory level)
    {
        base.OnTrimMemory(level);
        if (level is TrimMemory.RunningLow or TrimMemory.RunningCritical
            or TrimMemory.UiHidden or TrimMemory.Background
            || (int)level >= (int)TrimMemory.UiHidden)
        {
            CurrentModel?.ReleaseIdleModels();
        }
    }
}

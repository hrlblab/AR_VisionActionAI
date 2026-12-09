using System;
using System.Collections.Concurrent;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.UI;

namespace ARStarter.Playground.Perception
{
    public class LocalSpeechInput : MonoBehaviour
    {
        [Serializable] private class SpeechEvent
        {
            public string type;
            public string text;
            public string command;
            public string agentText;
            public string language;
            public bool dispatch;
            public int utteranceId;
            public int inferenceMs;
            public bool truncated;
        }

        // Network tasks never access Unity objects. A new connection owns new queues/tokens.
        private sealed class Connection : IDisposable
        {
            public readonly ClientWebSocket Socket = new();
            public readonly CancellationTokenSource Cancellation = new();
            public readonly ConcurrentQueue<string> Incoming = new();
            public readonly ConcurrentQueue<byte[]> Outgoing = new();
            public readonly SemaphoreSlim Signal = new(0);
            public volatile bool Finish;
            public volatile bool Closed;
            public string Error;
            public bool Ready;
            public int LastFinal;
            public void Dispose()
            {
                Cancellation.Cancel();
                Socket.Abort();
            }
        }

        public InputField Input;
        public Button RecordButton;
        public Text Label;
        public Text TranscriptText;
        public bool AutoSubmit = true;
        public bool DispatchToAgent = true;
        public string EndpointUrl;
        public string BridgeToken;
        public event Action<string, string> FinalCommand;
        public bool IsActive => connection != null;
        public bool IsListening => clip != null && !stopping;
        private Connection connection;
        private AudioClip clip;
        private string device;
        private int readPosition;
        private int chunkFrames;
        private float lastDrain;
        private float deadline;
        private bool stopping;

        private void Start()
        {
            if (RecordButton != null) RecordButton.onClick.AddListener(Toggle);
            if (Label != null) Label.text = "Live mic";
        }

        private void Toggle()
        {
            if (connection != null)
            {
                if (stopping) return;
                DrainAudio(true);
                if (connection == null) return;
                StopMicrophone();
                stopping = true;
                connection.Finish = true;
                connection.Signal.Release();
                deadline = Time.unscaledTime + 15f;
                Label.text = "Finishing";
                return;
            }

            if (Microphone.devices.Length == 0)
            { if(Label!=null)Label.text="Live mic";ShowStatus("No microphone found.");return; }
            try
            {
                var uri = new UriBuilder(!string.IsNullOrEmpty(EndpointUrl) ? EndpointUrl
                    : "http://127.0.0.1:8013");
                uri.Scheme = uri.Scheme == "https" ? "wss" : "ws";
                uri.Path = "/speech/stream"; uri.Query = "";
                connection = new Connection();
                if (!string.IsNullOrEmpty(BridgeToken))
                    connection.Socket.Options.SetRequestHeader("X-Lego-Bridge", BridgeToken);
                stopping = false;
                deadline = Time.unscaledTime + 45f;
                Label.text = "Connecting";
                ShowStatus("Connecting to local speech service...");
                _ = RunConnection(connection, uri.Uri);
            }
            catch (Exception e) { Shutdown(); ShowStatus(e.Message); }
        }

        public void StartListening() { if (connection == null) Toggle(); }
        // Explicit cancellation does not finalize buffered audio into a command.
        public void StopListeningImmediately()
        { Shutdown(); ShowStatus("Microphone off. Buffered speech discarded."); }

        private static async Task RunConnection(Connection state, Uri uri)
        {
            Task sender = null;
            Task receiver = null;
            try
            {
                using (var timeout = CancellationTokenSource.CreateLinkedTokenSource(state.Cancellation.Token))
                {
                    timeout.CancelAfter(TimeSpan.FromSeconds(10));
                    await state.Socket.ConnectAsync(uri, timeout.Token).ConfigureAwait(false);
                }
                sender = SendLoop(state);
                receiver = ReceiveLoop(state);
                await Task.WhenAny(sender, receiver).ConfigureAwait(false);
                state.Cancellation.Cancel();
                state.Socket.Abort();
                await Task.WhenAll(sender, receiver).ConfigureAwait(false);
            }
            catch (OperationCanceledException) { }
            catch (Exception e) { state.Error = e.Message; }
            finally
            {
                state.Cancellation.Cancel();
                state.Socket.Abort();
                // Ensure workers have left the socket before disposing its resources.
                if (sender != null) { try { await sender.ConfigureAwait(false); } catch (Exception) { } }
                if (receiver != null) { try { await receiver.ConfigureAwait(false); } catch (Exception) { } }
                state.Socket.Dispose();
                state.Closed = true;
            }
        }

        private static async Task SendLoop(Connection state)
        {
            bool sentStop = false;
            while (!state.Cancellation.IsCancellationRequested)
            {
                await state.Signal.WaitAsync(state.Cancellation.Token).ConfigureAwait(false);
                while (state.Outgoing.TryDequeue(out var bytes))
                {
                    using var timeout = CancellationTokenSource.CreateLinkedTokenSource(state.Cancellation.Token);
                    timeout.CancelAfter(TimeSpan.FromSeconds(5));
                    await state.Socket.SendAsync(new ArraySegment<byte>(bytes), WebSocketMessageType.Binary,
                        true, timeout.Token).ConfigureAwait(false);
                }
                if (state.Finish && !sentStop)
                {
                    sentStop = true;
                    await state.Socket.SendAsync(new ArraySegment<byte>(Encoding.UTF8.GetBytes("stop")),
                        WebSocketMessageType.Text, true, state.Cancellation.Token).ConfigureAwait(false);
                }
            }
        }

        private static async Task ReceiveLoop(Connection state)
        {
            var buffer = new byte[4096];
            var message = new StringBuilder();
            var decoder = Encoding.UTF8.GetDecoder();
            var chars = new char[4096];
            while (!state.Cancellation.IsCancellationRequested)
            {
                var result = await state.Socket.ReceiveAsync(new ArraySegment<byte>(buffer),
                    state.Cancellation.Token).ConfigureAwait(false);
                if (result.MessageType == WebSocketMessageType.Close) return;
                if (result.MessageType != WebSocketMessageType.Text) throw new InvalidOperationException("Expected speech JSON.");
                message.Append(chars, 0, decoder.GetChars(buffer, 0, result.Count, chars, 0, result.EndOfMessage));
                if (message.Length > 32768 || state.Incoming.Count > 32)
                    throw new InvalidOperationException("Speech receive buffer exceeded. Reconnect.");
                if (result.EndOfMessage)
                {
                    state.Incoming.Enqueue(message.ToString());
                    message.Clear();
                    decoder.Reset();
                }
            }
        }

        private void Update()
        {
            var state = connection;
            if (state == null) return;
            while (state == connection && state.Incoming.TryDequeue(out var json))
            {
                try { HandleEvent(state, JsonUtility.FromJson<SpeechEvent>(json)); }
                catch (Exception e) { Shutdown(); ShowStatus("Speech error: " + e.Message); return; }
            }
            if (state != connection) return;
            if (state.Closed)
            {
                Shutdown();
                if (!string.IsNullOrEmpty(state.Error)) ShowStatus("Disconnected: " + state.Error);
                return;
            }
            if ((!state.Ready || stopping) && Time.unscaledTime > deadline)
            {
                Shutdown(); ShowStatus("Speech timeout. Click Live mic to retry."); return;
            }
            if (clip != null) DrainAudio(false);
        }

        private void HandleEvent(Connection state, SpeechEvent message)
        {
            if (message == null) return;
            if (message.type == "ready" && !stopping)
            {
                device = Microphone.devices[0];
                clip = Microphone.Start(device, true, 10, 16000);
                if (clip == null) throw new InvalidOperationException("Microphone could not start.");
                readPosition = 0;
                chunkFrames = Mathf.RoundToInt(clip.frequency * 0.16f);
                lastDrain = Time.unscaledTime;
                state.Ready = true;
                Label.text = "Stop mic";
                ShowStatus("Listening. Speak a command, then pause.");
            }
            else if (message.type == "partial")
            {
                if (message.utteranceId > state.LastFinal) ShowStatus("... " + message.text);
            }
            else if (message.type == "final" && message.utteranceId > state.LastFinal)
            {
                state.LastFinal = message.utteranceId;
                if (string.IsNullOrWhiteSpace(message.text)) { ShowStatus("No clear speech. Try again."); return; }
                if (Input != null && !Input.isFocused) Input.text = message.text;
                var action = AutoSubmit && CanDispatch(message.type,message.dispatch,message.truncated,message.agentText);
                ShowStatus(message.text + (action ? "  [sent]" : "  [review / Run]") +
                    "  " + message.inferenceMs + " ms");
                if (action)
                {
                    FinalCommand?.Invoke(message.agentText, message.language);
                }
            }
            else if (message.type == "error")
            {
                ShowStatus(message.text); Shutdown();
            }
        }

        public static bool CanDispatch(string type,bool dispatch,bool truncated,string text)
        { return type == "final" && dispatch && !truncated && !string.IsNullOrWhiteSpace(text); }

        private void DrainAudio(bool flush)
        {
            var state = connection;
            if (clip == null || state == null || stopping) return;
            if (Time.unscaledTime - lastDrain > 8f)
            {
                Shutdown(); ShowStatus("Audio capture stalled. Reconnect to avoid replaying old speech."); return;
            }
            var position = Microphone.GetPosition(device);
            if (position < 0) { Shutdown(); ShowStatus("Microphone disconnected."); return; }
            var available = (position - readPosition + clip.samples) % clip.samples;
            while (available >= chunkFrames || (flush && available > 0))
            {
                if (state.Outgoing.Count >= 8)
                {
                    Shutdown(); ShowStatus("Audio network is behind. Reconnect."); return;
                }
                var frames = Math.Min(chunkFrames, available);
                var samples = new float[frames * clip.channels];
                if (!clip.GetData(samples, readPosition)) { Shutdown(); ShowStatus("Could not read mic."); return; }
                // Unity wraps GetData around the looping clip. Resample each complete chunk to 16 kHz.
                var outputFrames = Mathf.RoundToInt(frames * 16000f / clip.frequency);
                var bytes = new byte[outputFrames * 2];
                for (var i = 0; i < outputFrames; i++)
                {
                    var source = i * (float)clip.frequency / 16000f;
                    var a = Math.Min((int)source, frames - 1);
                    var b = Math.Min(a + 1, frames - 1);
                    float mono = 0;
                    for (var c = 0; c < clip.channels; c++)
                        mono += Mathf.Lerp(samples[a * clip.channels + c], samples[b * clip.channels + c], source - a);
                    var value = (short)(Mathf.Clamp(mono / clip.channels, -1f, 1f) * 32767f);
                    bytes[2 * i] = (byte)(value & 255);
                    bytes[2 * i + 1] = (byte)((value >> 8) & 255);
                }
                state.Outgoing.Enqueue(bytes);
                state.Signal.Release();
                readPosition = (readPosition + frames) % clip.samples;
                available -= frames;
                lastDrain = Time.unscaledTime;
            }
        }

        private void ShowStatus(string text)
        {
            if (TranscriptText != null) TranscriptText.text = text;
        }

        private void StopMicrophone()
        {
            if (clip == null) return;
            Microphone.End(device);
            Destroy(clip);
            clip = null;
        }

        private void Shutdown()
        {
            StopMicrophone();
            connection?.Dispose();
            connection = null;
            stopping = false;
            if (Label != null) Label.text = "Live mic";
        }

        private void OnDisable() { Shutdown(); }
        private void OnDestroy() { if (RecordButton != null) RecordButton.onClick.RemoveListener(Toggle); }
    }
}

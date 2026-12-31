import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { Activity, AlertTriangle, Camera, Check, CircleHelp, ClipboardList, HardHat, LayoutDashboard, LoaderCircle, Pause, Pencil, Play, RefreshCw, Settings, ShieldCheck, Siren, Trash2, Volume2, Wifi, WifiOff, X } from 'lucide-react';
import { api, WS_URL } from './services/api';
import { encodeFramePacket, fitDimensions } from './services/frameProtocol.mjs';
import {
  expireCompletedFrameSnapshots,
  FRAME_SNAPSHOT_RESULT_TIMEOUT_MS,
  markFrameResult,
  MAX_PENDING_FRAME_SNAPSHOTS,
  rememberPendingFrame,
  resolveDetectionFrame,
  type PendingFrame,
} from './services/latestFrame.mjs';
import DetectionOverlay from './components/DetectionOverlay';
import { formatConfidence, isNewerSequence, type LiveDetection } from './services/detectionOverlay';

const PPE = ['helmet', 'safety_vest', 'goggles', 'gloves', 'boots', 'mask'];
type PolygonPoint = [number, number];
type PolygonInput = { points: PolygonPoint[] | null; error: string | null };
type Incident = { incident_id: string; event_type: string; severity: string; status: string; track_id: number | null; occurred_at: string; occurrence_count: number; metadata?: any };
type Message = { type: string; payload: any };

function cameraStartError(error: unknown): string {
  const name = (error as { name?: string })?.name;
  if (name === 'NotAllowedError' || name === 'SecurityError') return 'Camera access was blocked. Allow camera access in the browser, then try again.';
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return 'No camera was found. Connect a camera and try again.';
  if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') return 'The camera could not be opened. It may be in use by another application.';
  if (name === 'OverconstrainedError') return 'The camera could not meet the requested video settings. Check the camera and try again.';
  if (error instanceof Error && error.message) return error.message;
  return 'Could not start the camera. Check browser permissions and try again.';
}

function parseZonePolygon(value: string): PolygonInput {
  let parsed: unknown;
  try { parsed = JSON.parse(value); } catch { return { points: null, error: 'Enter valid JSON containing coordinate pairs.' }; }
  if (!Array.isArray(parsed) || parsed.length < 3 || parsed.length > 128) return { points: null, error: 'Use between 3 and 128 [x, y] coordinate pairs.' };
  const points: PolygonPoint[] = [];
  for (let index = 0; index < parsed.length; index += 1) {
    const point = parsed[index];
    if (!Array.isArray(point) || point.length !== 2 || point.some(value => typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1)) {
      return { points: null, error: `Point ${index + 1} must contain two finite numbers between 0 and 1.` };
    }
    points.push([point[0], point[1]]);
  }
  if (new Set(points.map(([x, y]) => `${x},${y}`)).size < 3) return { points: null, error: 'Use at least three distinct coordinate points.' };
  const twiceArea = points.reduce((sum, [x, y], index) => {
    const [nextX, nextY] = points[(index + 1) % points.length];
    return sum + x * nextY - nextX * y;
  }, 0);
  if (Math.abs(twiceArea) < 1e-8) return { points: null, error: 'The points must enclose a non-zero area.' };
  return { points, error: null };
}

export default function App() {
  const [page, setPage] = useState('Overview');
  const [health, setHealth] = useState<any>(null), [status, setStatus] = useState<any>(null), [camera, setCamera] = useState<any>(null);
  const [incidents, setIncidents] = useState<Incident[]>([]), [recentIncidents, setRecentIncidents] = useState<Incident[]>([]), [incidentTotal, setIncidentTotal] = useState(0), [incidentOffset, setIncidentOffset] = useState(0), [incidentLoadError, setIncidentLoadError] = useState(''), [incidentActions, setIncidentActions] = useState<Record<string, 'acknowledge' | 'resolve'>>({}), [clearingResolved, setClearingResolved] = useState(false), [stats, setStats] = useState<any>(null), [configuration, setConfiguration] = useState<any>(null), [zones, setZones] = useState<any>(null);
  const [selected, setSelected] = useState<any>(null), [filter, setFilter] = useState('outstanding'), [socketState, setSocketState] = useState('Disconnected'), [stale, setStale] = useState(true);
  const [detections, setDetections] = useState<LiveDetection[]>([]), [workers, setWorkers] = useState<any[]>([]), [liveAt, setLiveAt] = useState(''), [hasLatestFrame, setHasLatestFrame] = useState(false);
  const [processedFrame, setProcessedFrame] = useState<PendingFrame | null>(null);
  const [busy, setBusy] = useState(false), [loading, setLoading] = useState(true), [notice, setNotice] = useState(''), [saving, setSaving] = useState(false), [sound, setSound] = useState(false);
  const [cameraAction, setCameraAction] = useState<'starting' | 'stopping' | null>(null), [processingFrame, setProcessingFrame] = useState(false);
  const [session, setSession] = useState<string | null>(null), [cameraError, setCameraError] = useState(''), [inferenceError, setInferenceError] = useState('');
  const videoRef = useRef<HTMLVideoElement>(null), canvasRef = useRef<HTMLCanvasElement>(null), streamRef = useRef<MediaStream | null>(null), socketRef = useRef<WebSocket | null>(null), seqRef = useRef(0), latestDetectionSequenceRef = useRef(-1), latestPairedSequenceRef = useRef(-1), latestComplianceSequenceRef = useRef(-1), pendingFramesRef = useRef(new Map<number, PendingFrame>()), processedFrameRef = useRef<PendingFrame | null>(null), pendingRef = useRef(false), pendingSequenceRef = useRef<number | null>(null), cameraAttachedRef = useRef(false), timerRef = useRef<number | null>(null), reconnectRef = useRef<number | null>(null), delayRef = useRef(1000), sessionRef = useRef<string | null>(null), activeRef = useRef(false), soundRef = useRef(sound);
  const profileEnabledRef = useRef(new URLSearchParams(window.location.search).get('profile') === '1'), profileFramesRef = useRef(new Map<number, any>()), previousScheduleRef = useRef<number | null>(null), skippedTicksRef = useRef(0);
  const filterRef = useRef(filter);
  filterRef.current = filter;
  soundRef.current = sound;

  const clearFrameImages = useCallback(() => {
    for (const frame of pendingFramesRef.current.values()) URL.revokeObjectURL(frame.url);
    pendingFramesRef.current.clear();
    if (processedFrameRef.current) URL.revokeObjectURL(processedFrameRef.current.url);
    processedFrameRef.current = null;
    setProcessedFrame(null);
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [incidentResult, recentResult, dashboardResult] = await Promise.allSettled([
        api.incidents(`status=${filter}&limit=20&offset=${incidentOffset}`),
        api.incidents('status=outstanding&limit=5&offset=0'),
        Promise.all([api.health(), api.status(), api.camera(), api.statistics(), api.config(), api.zones()]),
      ]);
      if (incidentResult.status === 'fulfilled') {
        setIncidents(incidentResult.value.items); setIncidentTotal(incidentResult.value.total); setIncidentLoadError('');
      } else setIncidentLoadError(incidentResult.reason instanceof Error ? incidentResult.reason.message : 'Incident records could not be loaded.');
      if (recentResult.status === 'fulfilled') setRecentIncidents(recentResult.value.items);
      if (dashboardResult.status === 'fulfilled') {
        const [nextHealth, nextStatus, nextCamera, nextStats, nextConfiguration, nextZones] = dashboardResult.value;
        setHealth(nextHealth); setStatus(nextStatus); setCamera(nextCamera); setStats(nextStats); setConfiguration(nextConfiguration); setZones(nextZones);
      }
      if (incidentResult.status === 'rejected') throw incidentResult.reason;
      if (recentResult.status === 'rejected') throw recentResult.reason;
      if (dashboardResult.status === 'rejected') throw dashboardResult.reason;
    } finally { setLoading(false); }
  }, [filter, incidentOffset]);
  useEffect(() => { refresh().catch(e => setNotice(e.message)); const id = window.setInterval(() => refresh().catch(e => setNotice(e.message)), 15000); return () => clearInterval(id); }, [refresh]);
  useEffect(() => { const id = window.setInterval(() => { expireCompletedFrameSnapshots(pendingFramesRef.current, performance.now(), FRAME_SNAPSHOT_RESULT_TIMEOUT_MS, frame => URL.revokeObjectURL(frame.url)); if (liveAt && Date.now() - Date.parse(liveAt) > 5000) { setStale(true); setDetections([]); setWorkers([]); setHasLatestFrame(false); clearFrameImages(); } }, 1000); return () => clearInterval(id); }, [liveAt, clearFrameImages]);

  const connectSocket = useCallback((sid: string) => {
    if (!activeRef.current) return;
    const ws = new WebSocket(WS_URL); socketRef.current = ws; ws.binaryType = 'arraybuffer';
    ws.onopen = () => { ws.send(JSON.stringify({ type: 'attach_camera', version: 1, payload: { session_id: sid } })); };
    ws.onmessage = ev => {
      if (typeof ev.data !== 'string') return;
      const handlingStartedAt = performance.now();
      const message: Message = JSON.parse(ev.data);
      if (message.type === 'camera_attached') { cameraAttachedRef.current = true; setSocketState('Connected'); setInferenceError(''); delayRef.current = 1000; setCamera(message.payload); refresh().catch(() => {}); }
      if (message.type === 'frame_result') {
        const sequence = message.payload.sequence;
        markFrameResult(pendingFramesRef.current, sequence, performance.now());
        if (pendingSequenceRef.current === sequence) {
          pendingRef.current = false;
          pendingSequenceRef.current = null;
          setProcessingFrame(false);
        }
        if (profileEnabledRef.current) {
          const profile = profileFramesRef.current.get(sequence);
          if (profile) {
            profile.frameResultSeen = true;
            console.info('[hse-frame-profile]', JSON.stringify({ type: 'frame_result', sequence, capture_to_result_ms: performance.now() - profile.captureStartedAt, send_to_result_ms: performance.now() - profile.sentAt, result_handling_ms: performance.now() - handlingStartedAt, skipped_timer_ticks: profile.skippedTimerTicks }));
            if (profile.detectionSeen) profileFramesRef.current.delete(sequence);
          }
        }
      }
      if (message.type === 'error') {
        pendingRef.current = false;
        pendingSequenceRef.current = null;
        setProcessingFrame(false);
        const code = message.payload.code;
        if (profileEnabledRef.current) console.info('[hse-frame-profile]', JSON.stringify({ type: 'frame_error', sequence: seqRef.current || null, code }));
        const detail = message.payload.detail || code;
        setCameraError(detail);
        if (code === 'inference_unavailable') setInferenceError(detail || 'Inference is unavailable.');
        else if (code === 'camera_unavailable') setInferenceError('Camera connection is unavailable.');
        setHasLatestFrame(false); setDetections([]); setWorkers([]); clearFrameImages();
        if (code === 'invalid_session') {
          activeRef.current = false;
          cameraAttachedRef.current = false;
          pendingSequenceRef.current = null;
          setStale(true);
          if (timerRef.current !== null) clearInterval(timerRef.current);
          if (reconnectRef.current !== null) clearTimeout(reconnectRef.current);
          pendingRef.current = false;
          setSocketState('Session expired');
          setCameraError('The backend monitoring session expired. Stop and start monitoring to reconnect.');
          socketRef.current = null;
          ws.close();
        } else if (code === 'camera_unavailable' || code === 'inference_unavailable') {
          cameraAttachedRef.current = false;
          setStale(true);
          setSocketState(code === 'inference_unavailable' ? 'Inference unavailable' : 'Camera unavailable');
        }
      }
      if (message.type === 'status') setCamera(message.payload);
      if (message.type === 'detections' && message.payload.session_id === sessionRef.current) {
        const sequence = message.payload.sequence;
        const resolvedFrame = resolveDetectionFrame(pendingFramesRef.current, sequence, latestDetectionSequenceRef.current, frame => URL.revokeObjectURL(frame.url));
        if (!resolvedFrame.accepted) return;
        latestDetectionSequenceRef.current = resolvedFrame.sequence;
        if (pendingSequenceRef.current === sequence) {
          pendingRef.current = false;
          pendingSequenceRef.current = null;
          setProcessingFrame(false);
        }
        if (!resolvedFrame.snapshot) return;
        latestPairedSequenceRef.current = sequence;
        setDetections(Array.isArray(message.payload.detections) ? message.payload.detections : []);
        setHasLatestFrame(true);
        setLiveAt(message.payload.processed_at);
        setStale(false);
        setInferenceError('');
        if (processedFrameRef.current) URL.revokeObjectURL(processedFrameRef.current.url);
        processedFrameRef.current = resolvedFrame.snapshot;
        setProcessedFrame(resolvedFrame.snapshot);
        if (profileEnabledRef.current) {
          const seq = message.payload.sequence;
          const profile = profileFramesRef.current.get(seq);
          if (profile) {
            profile.detectionSeen = true;
            console.info('[hse-frame-profile]', JSON.stringify({ type: 'detection_overlay_update', sequence: seq, capture_to_result_ms: performance.now() - profile.captureStartedAt, send_to_result_ms: performance.now() - profile.sentAt, result_handling_ms: performance.now() - handlingStartedAt }));
            if (profile.frameResultSeen) profileFramesRef.current.delete(seq);
          }
        }
      }
      if (message.type === 'compliance' && message.payload.session_id === sessionRef.current && message.payload.sequence === latestPairedSequenceRef.current && isNewerSequence(message.payload.sequence, latestComplianceSequenceRef.current)) {
        latestComplianceSequenceRef.current = message.payload.sequence;
        setWorkers(Array.isArray(message.payload.workers) ? message.payload.workers : []);
      }
      if (message.type === 'safety_event' && message.payload.action === 'raised' && soundRef.current) beep();
      if (message.type === 'incident') {
        setRecentIncidents(rows => [message.payload, ...rows.filter(x => x.incident_id !== message.payload.incident_id)].slice(0, 5));
        if (filterRef.current === 'outstanding' || filterRef.current === message.payload.status) {
          setIncidents(rows => [message.payload, ...rows.filter(x => x.incident_id !== message.payload.incident_id)].slice(0, 20));
        }
        refresh().catch(() => {});
      }
    };
    ws.onclose = () => {
      if (!activeRef.current) return;
      profileFramesRef.current.clear();
      setSocketState('Reconnecting'); setStale(true); setInferenceError('Inference data unavailable: WebSocket disconnected.'); setDetections([]); setWorkers([]); setHasLatestFrame(false); setProcessingFrame(false); clearFrameImages(); pendingRef.current = false; pendingSequenceRef.current = null; cameraAttachedRef.current = false;
      reconnectRef.current = window.setTimeout(() => { refresh().catch(() => {}); connectSocket(sid); }, delayRef.current);
      delayRef.current = Math.min(15000, delayRef.current * 2);
    };
    ws.onerror = () => { profileFramesRef.current.clear(); pendingRef.current = false; pendingSequenceRef.current = null; setSocketState('Connection issue'); setInferenceError('Inference data unavailable: WebSocket connection issue.'); setHasLatestFrame(false); setProcessingFrame(false); setDetections([]); setWorkers([]); clearFrameImages(); };
  }, [refresh, clearFrameImages]);

  const transmitFrames = useCallback(() => {
    if (timerRef.current !== null) clearInterval(timerRef.current);
    timerRef.current = window.setInterval(async () => {
      const tickAt = performance.now();
      const scheduleDelayMs = previousScheduleRef.current === null ? 0 : Math.max(0, tickAt - previousScheduleRef.current - 100);
      previousScheduleRef.current = tickAt;
      const video = videoRef.current, canvas = canvasRef.current, ws = socketRef.current, sid = sessionRef.current;
      if (!activeRef.current) return;
      if (!video || !canvas || !sid || !ws || ws.readyState !== WebSocket.OPEN || !cameraAttachedRef.current || pendingRef.current || pendingFramesRef.current.size >= MAX_PENDING_FRAME_SNAPSHOTS || video.videoWidth === 0) { skippedTicksRef.current += 1; return; }
      pendingRef.current = true;
      const sequence = seqRef.current + 1;
      const captureStartedAt = performance.now();
      const size = fitDimensions(video.videoWidth, video.videoHeight); canvas.width = size.width; canvas.height = size.height;
      canvas.getContext('2d')?.drawImage(video, 0, 0, size.width, size.height);
      const drawDoneAt = performance.now();
      const jpegStartedAt = drawDoneAt;
      canvas.toBlob(async blob => {
        if (!blob || ws.readyState !== WebSocket.OPEN) {
          pendingRef.current = false;
          setProcessingFrame(false);
          if (profileEnabledRef.current) console.info('[hse-frame-profile]', JSON.stringify({ type: 'frame_dropped', sequence, reason: !blob ? 'jpeg_encode_failed' : 'socket_not_open', schedule_delay_ms: scheduleDelayMs }));
          return;
        }
        seqRef.current = sequence;
        const frame: PendingFrame = { url: URL.createObjectURL(blob), width: size.width, height: size.height };
        if (!rememberPendingFrame(pendingFramesRef.current, sequence, frame)) {
          URL.revokeObjectURL(frame.url);
          pendingRef.current = false;
          return;
        }
        try {
          const arrayBufferStartedAt = performance.now();
          const jpeg = new Uint8Array(await blob.arrayBuffer());
          const jpegReadMs = performance.now() - arrayBufferStartedAt;
          const packetStartedAt = performance.now();
          const packet = encodeFramePacket({ session_id: sid, sequence, captured_at: new Date().toISOString(), width: size.width, height: size.height }, jpeg);
          const packetPreparationMs = performance.now() - packetStartedAt;
          pendingSequenceRef.current = sequence;
          ws.send(packet);
          setProcessingFrame(true);
          if (profileEnabledRef.current) {
            profileFramesRef.current.set(sequence, { captureStartedAt, sentAt: performance.now(), detectionSeen: false, frameResultSeen: false, skippedTimerTicks: skippedTicksRef.current });
            console.info('[hse-frame-profile]', JSON.stringify({ type: 'frame_sent', sequence, schedule_delay_ms: scheduleDelayMs, canvas_draw_ms: drawDoneAt - captureStartedAt, jpeg_encode_ms: performance.now() - jpegStartedAt - jpegReadMs - packetPreparationMs, jpeg_read_ms: jpegReadMs, packet_preparation_ms: packetPreparationMs, packet_bytes: packet.byteLength, dimensions: [size.width, size.height], skipped_timer_ticks: skippedTicksRef.current }));
          }
          skippedTicksRef.current = 0;
        }
        catch (error) { URL.revokeObjectURL(frame.url); pendingFramesRef.current.delete(sequence); pendingRef.current = false; pendingSequenceRef.current = null; setProcessingFrame(false); setCameraError(error instanceof Error ? error.message : 'Frame encoding failed'); }
      }, 'image/jpeg', 0.75);
    }, 100);
  }, []);

  const startCamera = async () => {
    if (busy) return;
    setBusy(true); setCameraAction('starting'); setCameraError('');
    let media: MediaStream | null = null;
    let backendSessionStarted = false;
    let cameraTrackEnded = false;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser does not provide camera access in the current context. Use localhost or HTTPS.');
      media = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      streamRef.current = media;
      if (videoRef.current) { videoRef.current.srcObject = media; await videoRef.current.play(); }
      media.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        cameraTrackEnded = true;
        if (!activeRef.current) return;
        setCameraError('The camera feed ended. Check the camera connection, then start monitoring again.');
        void stopCamera();
      }, { once: true }));
      const response = await api.start();
      backendSessionStarted = true;
      if (cameraTrackEnded) throw new Error('The camera disconnected before monitoring could start. Check the camera and try again.');
      clearFrameImages(); profileFramesRef.current.clear(); skippedTicksRef.current = 0; previousScheduleRef.current = null; setInferenceError(''); setProcessingFrame(false); activeRef.current = true; cameraAttachedRef.current = false; sessionRef.current = response.session_id; setSession(response.session_id); seqRef.current = 0; latestDetectionSequenceRef.current = -1; latestPairedSequenceRef.current = -1; latestComplianceSequenceRef.current = -1; pendingSequenceRef.current = null; pendingRef.current = false; setDetections([]); setWorkers([]); setHasLatestFrame(false); setLiveAt(''); setStale(true); setSocketState('Connecting'); connectSocket(response.session_id); transmitFrames(); setCamera(response);
    } catch (error) {
      setCameraError(cameraStartError(error));
      activeRef.current = false;
      if (backendSessionStarted) await api.stop().catch(() => {});
      if (timerRef.current !== null) clearInterval(timerRef.current);
      if (reconnectRef.current !== null) clearTimeout(reconnectRef.current);
      socketRef.current?.close(); socketRef.current = null;
      sessionRef.current = null; cameraAttachedRef.current = false; pendingRef.current = false; pendingSequenceRef.current = null;
      setSession(null); setSocketState('Disconnected'); setProcessingFrame(false);
      media?.getTracks().forEach(track => track.stop());
      if (streamRef.current === media) streamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
    }
    finally { setBusy(false); setCameraAction(null); }
  };
  const stopCamera = async () => {
    if (busy) return;
    setBusy(true); setCameraAction('stopping');
    activeRef.current = false; cameraAttachedRef.current = false; profileFramesRef.current.clear(); if (timerRef.current !== null) clearInterval(timerRef.current); if (reconnectRef.current !== null) clearTimeout(reconnectRef.current); clearFrameImages();
    socketRef.current?.close(); socketRef.current = null; streamRef.current?.getTracks().forEach(track => track.stop()); streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    sessionRef.current = null; setSession(null); setSocketState('Disconnected'); setStale(true); setDetections([]); setWorkers([]); setHasLatestFrame(false); setProcessingFrame(false); setLiveAt(''); setInferenceError(''); latestDetectionSequenceRef.current = -1; latestPairedSequenceRef.current = -1; latestComplianceSequenceRef.current = -1; pendingRef.current = false; pendingSequenceRef.current = null;
    try { setCamera(await api.stop()); } catch (error) { setNotice(error instanceof Error ? error.message : 'Could not stop camera session'); }
    finally { setBusy(false); setCameraAction(null); }
  };

  const refreshIncident = async (id: string) => { try { setSelected(await api.incident(id)); } catch (e) { setNotice(`Could not load incident details: ${(e as Error).message}`); } };
  const actionIncident = async (id: string, action: 'acknowledge' | 'resolve') => {
    const current = incidents.find(item => item.incident_id === id) || (selected?.incident_id === id ? selected : null);
    if (!current || incidentActions[id]) return;
    if ((action === 'acknowledge' && current.status !== 'pending_review') || (action === 'resolve' && !['pending_review', 'acknowledged'].includes(current.status))) return;
    setIncidentActions(actions => ({ ...actions, [id]: action }));
    try {
      const updated: Incident = await api[action](id);
      setIncidents(rows => rows.filter(item => !(item.incident_id === id && filter && updated.status !== filter)).map(item => item.incident_id === id ? updated : item));
      if (selected?.incident_id === id) setSelected(updated);
      setNotice(`Incident ${updated.status.replaceAll('_', ' ')}.`);
      try { await refresh(); }
      catch (error) { setNotice(`Incident ${updated.status.replaceAll('_', ' ')}; the list refresh failed: ${(error as Error).message}`); }
    } catch (error) {
      setNotice(`Incident update was not confirmed: ${(error as Error).message}`);
    } finally {
      setIncidentActions(actions => { const next = { ...actions }; delete next[id]; return next; });
    }
  };
  const clearResolvedHistory = async () => {
    if (clearingResolved || !window.confirm('Permanently delete all resolved incidents and their event history? Active and acknowledged incidents will not be deleted.')) return;
    setClearingResolved(true);
    try {
      const result = await api.clearResolvedIncidents();
      if (selected?.status === 'resolved') setSelected(null);
      // The backend has confirmed deletion. Keep the resolved view truthful
      // even if a follow-up list request fails.
      if (filter === 'resolved') { setIncidents([]); setIncidentTotal(0); }
      const summary = `${result.deleted_count} resolved incident${result.deleted_count === 1 ? '' : 's'} deleted.`;
      try {
        await refresh();
        setNotice(summary);
      } catch (error) {
        setNotice(`${summary} The list refresh failed: ${(error as Error).message}`);
      }
    } catch (error) {
      setNotice(`Resolved history was not cleared: ${(error as Error).message}`);
    } finally { setClearingResolved(false); }
  };
  const saveRequirements = async (classes: string[]) => { setSaving(true); try { await api.savePpe(classes); await refresh(); setNotice('PPE requirements saved.'); } catch (e) { setNotice((e as Error).message); } finally { setSaving(false); } };
  const beep = () => { try { const ctx = new AudioContext(); const osc = ctx.createOscillator(); const gain = ctx.createGain(); osc.frequency.value = 740; gain.gain.value = 0.12; osc.connect(gain); gain.connect(ctx.destination); osc.start(); osc.stop(ctx.currentTime + 0.16); osc.onended = () => void ctx.close(); } catch { setNotice('Audio is unavailable in this browser.'); } };
  useEffect(() => () => { activeRef.current = false; if (timerRef.current !== null) clearInterval(timerRef.current); socketRef.current?.close(); streamRef.current?.getTracks().forEach(t => t.stop()); for (const frame of pendingFramesRef.current.values()) URL.revokeObjectURL(frame.url); pendingFramesRef.current.clear(); if (processedFrameRef.current) URL.revokeObjectURL(processedFrameRef.current.url); }, []);

  const activeCount = stats?.by_status?.pending_review || 0, acknowledged = stats?.by_status?.acknowledged || 0;
  const openIncidents = activeCount + acknowledged;
  const assessedWorkers = workers.filter(worker => worker.state === 'compliant' || worker.state === 'non_compliant');
  const compliantWorkers = workers.filter(worker => worker.state === 'compliant').length;
  const complianceValue = configuration === null ? 'Checking' : !configuration.ppe?.active ? 'Not configured' : stale || !hasLatestFrame ? 'Waiting' : assessedWorkers.length ? `${Math.round(compliantWorkers / assessedWorkers.length * 100)}%` : 'Indeterminate';
  const complianceNote = configuration === null ? 'Checking PPE requirements' : !configuration.ppe?.active ? 'Requirements are inactive' : stale || !hasLatestFrame ? 'No current assessment' : `${compliantWorkers} compliant | ${workers.filter(worker => worker.state === 'non_compliant').length} non-compliant | ${workers.filter(worker => worker.state === 'indeterminate').length} indeterminate`;
  const monitoringValue = !session ? 'Stopped' : socketState === 'Session expired' ? 'Session expired' : socketState === 'Connected' ? stale ? liveAt ? 'No recent result' : 'Waiting for result' : 'Live' : socketState;
  const inferenceResultState = !session ? 'Stopped' : socketState === 'Session expired' ? 'Session expired' : socketState === 'Inference unavailable' || status?.inference?.configured === false ? 'Unavailable' : socketState === 'Camera unavailable' ? 'Camera unavailable' : socketState !== 'Connected' ? socketState : processingFrame ? 'Response pending' : liveAt && stale ? 'No recent result' : hasLatestFrame ? 'Result received' : 'Waiting for first result';
  const cameraResultState = !session ? 'Stopped' : camera?.camera_connected ? 'Connected' : socketState === 'Camera unavailable' ? 'Unavailable' : 'Waiting for connection';
  const nav = [{ label: 'Overview', icon: LayoutDashboard }, { label: 'Live Monitoring', icon: Camera }, { label: 'Incidents', icon: ClipboardList }, { label: 'Configuration', icon: Settings }];
  const heading = page === 'Overview' ? 'Operations overview' : page;
  const description = page === 'Overview' ? 'Live safety monitoring and current system status.' : page === 'Live Monitoring' ? 'Browser camera feed and real-time model output.' : page === 'Incidents' ? 'Review, acknowledge and resolve safety events.' : 'Set the rules used by active monitoring sessions.';
  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-icon"><HardHat size={25}/></div><div><strong>HSE</strong><span>Vision Monitor</span></div></div>
      <div className="sidebar-label">MONITORING</div>
      <nav aria-label="Main navigation">{nav.map(item => <button key={item.label} onClick={() => { setPage(item.label); if (item.label === 'Overview' || item.label === 'Incidents') { setFilter('outstanding'); setIncidentOffset(0); } }} className={page === item.label ? 'nav active' : 'nav'} aria-label={item.label} aria-current={page === item.label ? 'page' : undefined}><item.icon size={19}/><span>{item.label}</span>{item.label === 'Incidents' && openIncidents > 0 && <b>{openIncidents}</b>}</button>)}</nav>
      <div className={`system-card ${health?.status === 'ok' ? 'system-online' : 'system-offline'}`}><span className="system-dot"/><div><strong>{health?.status === 'ok' ? 'Backend online' : health ? 'Backend unavailable' : 'Checking backend'}</strong><small>{health?.status === 'ok' ? 'Local service connected' : 'API status unavailable'}</small></div></div>
      <div className="sidebar-bottom">Industrial HSE Vision Monitor</div>
    </aside>
    <main className="main">
      <header className="topbar"><span className="topbar-context">HSE Vision Monitor</span><div className="top-right"><span className={health?.status === 'ok' ? 'connection good' : 'connection bad'}><i/>{health?.status === 'ok' ? 'Backend connected' : health ? 'Backend offline' : 'Checking connection'}</span><button className={sound ? 'sound-control enabled' : 'sound-control'} onClick={() => setSound(value => !value)} aria-label={`Toggle alert sound, currently ${sound ? 'on' : 'off'}`} aria-pressed={sound}><Volume2 size={16}/><span>Alerts {sound ? 'on' : 'off'}</span></button><button className="icon-button" onClick={() => refresh().catch(e => setNotice(e.message))} aria-label="Refresh status"><RefreshCw size={17}/></button></div></header>
      <div className="content">
        <div className="page-heading"><div><div className="eyebrow">LOCAL MONITORING</div><h1>{heading}</h1><p>{description}</p></div></div>
        {notice && <div className="notice" role="status"><CircleHelp size={17}/><span>{notice}</span><button onClick={() => setNotice('')} aria-label="Dismiss message"><X size={16}/></button></div>}
        {page === 'Configuration' ? <Configuration config={configuration} zones={zones} loading={loading} retry={() => refresh().catch(e => setNotice(e.message))} save={saveRequirements} saving={saving} disabled={Boolean(session) || busy} onSaved={refresh}/> : page === 'Incidents' ? <IncidentView incidents={incidents} filter={filter} setFilter={(value: string) => { setFilter(value); setIncidentOffset(0); }} offset={incidentOffset} total={Math.max(incidentTotal, incidentOffset + incidents.length)} loading={loading && incidents.length === 0} error={incidentLoadError} retry={() => refresh().catch(e => setNotice(e.message))} actions={incidentActions} setOffset={setIncidentOffset} select={refreshIncident} action={actionIncident} selected={selected} close={() => setSelected(null)} clearHistory={clearResolvedHistory} clearing={clearingResolved}/> : <>
          {configuration !== null && !configuration.ppe?.active && <div className="warning-banner"><AlertTriangle size={20}/><div><strong>PPE monitoring is not configured</strong><span>Compliance cannot be determined until required items are selected.</span></div><button onClick={() => setPage('Configuration')}>Configure PPE rules </button></div>}
          <div className="metric-grid"><Metric title="WORKERS IN VIEW" value={stale || !hasLatestFrame ? 'Waiting' : workers.length} icon={<HardHat size={20}/>} tone="blue" note={stale || !hasLatestFrame ? 'Waiting for current frame' : 'Latest processed frame'}/><Metric title="PPE COMPLIANCE" value={complianceValue} icon={<ShieldCheck size={20}/>} tone="green" note={complianceNote}/><Metric title="OPEN INCIDENTS" value={stats ? openIncidents : loading ? 'Loading' : 'Unavailable'} icon={<Siren size={20}/>} tone="red" note={stats ? `${activeCount} pending | ${acknowledged} acknowledged` : loading ? 'Loading incident summary' : 'Incident summary unavailable'}/><Metric title="MONITORING" value={monitoringValue} icon={<Activity size={20}/>} tone="teal" note={status?.inference?.configured === true ? `Inference ready | ${(status.inference.device || 'cpu').toUpperCase()}` : status?.inference?.configured === false ? 'Inference not configured' : 'Checking inference status'}/></div>
          <div className="section-grid">
            <section className="panel monitor-panel"><div className="panel-head"><div><h2><span className={session && hasLatestFrame && !stale ? 'live-mark live-on' : 'live-mark'}/>Live camera</h2><p>Browser capture | backend inference</p></div><span className={socketState === 'Connected' ? 'pill good-pill' : 'pill muted-pill'}>{socketState === 'Connected' ? <Wifi size={14}/> : <WifiOff size={14}/>} {socketState}</span></div>
              <div className="video-box"><video ref={videoRef} muted playsInline aria-label="Live browser camera preview" data-testid="live-camera-preview"/><canvas ref={canvasRef} className="hidden"/>{!session && <div className="video-empty"><div><Camera size={34}/><strong>Camera is stopped</strong><span>Start monitoring to open a browser camera session.</span></div></div>}{session && (!hasLatestFrame || stale || processingFrame) && <div className="live-status-badge" role="status" data-testid="inference-stale-indicator">{socketState === 'Session expired' ? 'Session expired - restart monitoring' : socketState === 'Inference unavailable' || status?.inference?.configured === false ? 'Inference unavailable' : socketState === 'Camera unavailable' ? 'Camera connection unavailable' : socketState === 'Reconnecting' || socketState === 'Connection issue' ? 'Connection lost - reconnecting' : processingFrame ? 'Inference response pending' : liveAt ? 'No recent inference result' : 'Waiting for first inference result'}</div>}<div className="video-meta"><span data-testid="camera-runtime-state"><i className={cameraResultState === 'Connected' ? 'dot green-dot' : cameraResultState === 'Unavailable' ? 'dot amber-dot' : 'dot'}/>{`Camera ${cameraResultState.toLowerCase()}`}</span><span data-testid="inference-runtime-state"><i className={inferenceResultState === 'Result received' ? 'dot green-dot' : inferenceResultState === 'Unavailable' ? 'dot amber-dot' : 'dot'}/>{`Inference: ${inferenceResultState}`}</span></div></div>
              {processedFrame && !stale && <section className="inference-preview" aria-label="Latest AI inference frame" data-testid="inference-snapshot"><div className="inference-preview-head"><strong>Latest analysed frame</strong><small>Boxes match this captured frame</small></div><div className="inference-frame-stage"><img src={processedFrame.url} alt="Camera frame used for the latest AI inference"/><DetectionOverlay detections={detections} frameWidth={processedFrame.width} frameHeight={processedFrame.height}/></div></section>}
              <div className="monitor-controls"><div><strong>{session ? 'Monitoring session active' : 'Monitoring is stopped'}</strong><small>{session ? `Session ${session.slice(0, 8)} | ${liveAt ? `Last result ${new Date(liveAt).toLocaleTimeString()}` : 'Waiting for first inference result'}` : 'Camera and inference are inactive until started'}</small></div><button disabled={busy} className={session ? 'button stop-button' : 'button primary-button'} onClick={() => session ? stopCamera() : startCamera()}>{busy ? <LoaderCircle className="spin" size={17}/> : session ? <Pause size={16}/> : <Play size={16}/>} {busy ? cameraAction === 'stopping' ? 'Stopping...' : 'Starting...' : session ? 'Stop monitoring' : 'Start monitoring'}</button></div>{cameraError && <div className="inline-error" role="alert"><AlertTriangle size={16}/>{cameraError}</div>}
              <div className="detection-summary"><div className="summary-heading"><strong>Latest frame detections</strong><span>{stale || !hasLatestFrame ? 'Waiting' : `${detections.length} detected`}</span></div><div>{inferenceError ? <small>{inferenceError}</small> : status?.inference?.configured === false || socketState === 'Inference unavailable' ? <small>Inference is unavailable.</small> : socketState !== 'Connected' ? <small>Inference results are unavailable while the backend connection is {socketState.toLowerCase()}.</small> : processingFrame ? <small>Frame sent; waiting for the backend inference result.</small> : stale && liveAt ? <small>No recent inference result has arrived.</small> : !hasLatestFrame ? <small>Waiting for the first processed frame.</small> : detections.length ? detections.map((d, i) => <span className="detection-item" key={`${d.class_name}-${i}`}><b>{d.class_name.replace('_', ' ')}</b> {formatConfidence(d.confidence)}{d.track_id ? ` | #${d.track_id}` : ''}</span>) : <small>No objects detected in the latest frame.</small>}</div></div>
            </section>
            <section className="panel worker-panel"><div className="panel-head"><div><h2>Worker compliance</h2><p>Current processed frame</p></div><span className="pill muted-pill">{stale || !hasLatestFrame ? 'Waiting' : `${workers.length} ${workers.length === 1 ? 'worker' : 'workers'}`}</span></div><div className="worker-list">{stale || !hasLatestFrame || workers.length === 0 ? <Empty icon={<HardHat size={23}/>} title={configuration === null ? 'Checking PPE configuration' : !configuration.ppe?.active ? 'Compliance is inactive' : stale || !hasLatestFrame ? 'No current worker data' : 'No workers detected'} description={configuration === null ? 'Worker compliance state is unavailable until configuration loads.' : !configuration.ppe?.active ? 'Select required PPE in Configuration to enable compliance checks.' : stale || !hasLatestFrame ? 'Worker information appears after the backend processes a live frame.' : 'No tracked people were returned in the latest frame.'}/> : workers.map((worker, i) => <div className="worker-row" key={`${worker.track_id}-${i}`}><div className="worker-avatar">{String(worker.track_id ?? '?').padStart(2, '0')}</div><div className="worker-info"><strong>Worker #{worker.track_id ?? 'untracked'}</strong><small>{worker.required_items?.length || 0} required items</small><div className="ppe-chips">{Object.entries(worker.items || {}).map(([name, item]: any) => <span key={name} className={item.state === 'present' ? 'chip good-chip' : item.state === 'missing' ? 'chip bad-chip' : 'chip'}>{name.replace('_', ' ')} | {item.state}</span>)}</div></div><span className={`state state-${worker.state}`}>{String(worker.state || 'indeterminate').replace('_', ' ')}</span></div>)}</div><div className="panel-foot"><span>{configuration === null ? 'PPE configuration unavailable' : configuration.ppe?.active ? 'PPE requirements configured' : 'PPE requirements inactive'}</span><span className="freshness"><i className={stale || !hasLatestFrame ? 'dot amber-dot' : 'dot green-dot'}/>{!session ? 'STOPPED' : processingFrame ? 'PROCESSING' : stale || !hasLatestFrame ? 'WAITING' : 'CURRENT'}</span></div></section>
          </div>
          <section className="panel incident-panel"><div className="panel-head"><div><h2>Recent outstanding incidents</h2><p>Active and acknowledged safety events</p></div><button className="text-button" onClick={() => { setFilter('outstanding'); setIncidentOffset(0); setPage('Incidents'); }}>View incidents</button></div><IncidentTable rows={recentIncidents.slice(0, 5)} error={incidentLoadError} retry={() => refresh().catch(e => setNotice(e.message))} actions={incidentActions} select={refreshIncident} action={actionIncident} emptyTitle="No outstanding incidents" emptyDescription="Active and acknowledged safety events will appear here."/></section>
          <section className="system-status" aria-label="Monitoring feature status"><StatusItem title="Camera" value={camera?.camera_connected ? 'Connected' : session ? 'Waiting for browser' : 'Stopped'} active={Boolean(camera?.camera_connected)}/><StatusItem title="Inference" value={status?.inference?.configured === true ? `Ready on ${(status.inference.device || 'cpu').toUpperCase()}` : status?.inference?.configured === false ? 'Not configured' : 'Checking'} active={status?.inference?.configured === true}/><StatusItem title="PPE rules" value={configuration?.ppe?.active ? `${configuration.ppe.required_classes?.length || 0} required classes` : 'Not configured'} active={Boolean(configuration?.ppe?.active)}/><StatusItem title="Restricted zones" value={zones?.active ? `${zones.configured} active` : 'Inactive'} active={Boolean(zones?.active)}/></section>
        </>}
        <footer>HSE Vision Monitor <span>Local monitoring | CPU inference | Decision support</span></footer>
      </div>
    </main>
  </div>;
}

function StatusItem({ title, value, active }: { title: string; value: string; active: boolean }) { return <div className="status-item"><span className={`status-indicator ${active ? 'active' : ''}`}/><div><small>{title}</small><strong>{value}</strong></div></div>; }
function Metric({ title, value, icon, tone, note }: any) { return <div className="metric"><div className="metric-top"><span>{title}</span><i className={`metric-icon ${tone}`}>{icon}</i></div><strong>{value}</strong><small>{note}</small></div>; }
function Empty({ icon, title, description }: any) { return <div className="empty"><span>{icon}</span><strong>{title}</strong><small>{description}</small></div>; }
function incidentTimestamp(value?: string) {
  if (!value) return 'Unavailable';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? 'Unavailable' : date.toLocaleString();
}
function IncidentTable({ rows, select, action, actions = {}, error = '', retry, emptyTitle = 'No incidents recorded', emptyDescription = 'New events will appear here when generated by active safety rules.' }: any) {
  if (error) return <div className="incident-load-error" role="alert"><div><strong>Incident records unavailable</strong><span>{error}</span></div><button onClick={retry}>Retry</button></div>;
  if (!rows?.length) return <Empty icon={<ShieldCheck size={22}/>} title={emptyTitle} description={emptyDescription}/>;
  return <div className="table-scroll"><table><thead><tr><th>EVENT</th><th>WORKER / ZONE</th><th>SEVERITY</th><th>TIME</th><th>STATUS</th><th>ACTION</th></tr></thead><tbody>{rows.map((item: Incident) => {
    const zone = item.metadata?.zone_name || item.metadata?.zone_id;
    const actionPending = actions[item.incident_id];
    return <tr key={item.incident_id} onClick={() => select(item.incident_id)}><td><strong>{item.event_type.replaceAll('_', ' ')}</strong><small>{item.occurrence_count > 1 ? `${item.occurrence_count} occurrences` : item.incident_id.slice(0, 8)}</small></td><td>{item.track_id !== null && item.track_id !== undefined ? `#${item.track_id}` : 'Unknown'}{zone && <small>Zone: {zone}</small>}</td><td><span className={`severity ${item.severity}`}>{item.severity}</span></td><td>{incidentTimestamp(item.occurred_at)}</td><td><span className={`incident-status ${item.status}`}>{incidentStatusLabel(item.status)}</span></td><td><div className="row-actions" onClick={event => event.stopPropagation()}>{item.status === 'pending_review' && <button disabled={Boolean(actionPending)} onClick={() => action(item.incident_id, 'acknowledge')}>{actionPending === 'acknowledge' ? 'Savingâ€¦' : 'Acknowledge'}</button>}{['pending_review', 'acknowledged'].includes(item.status) && <button disabled={Boolean(actionPending)} onClick={() => action(item.incident_id, 'resolve')}>{actionPending === 'resolve' ? 'Savingâ€¦' : 'Resolve'}</button>}</div></td></tr>;
  })}</tbody></table></div>;
}
function incidentStatusLabel(status: string) {
  if (status === 'pending_review') return 'Active';
  if (status === 'acknowledged') return 'Acknowledged';
  if (status === 'resolved') return 'Resolved';
  if (status === 'false_alarm') return 'False alarm';
  return status.replaceAll('_', ' ');
}
function IncidentView({ incidents, filter, setFilter, offset, total, loading, error, retry, actions, setOffset, select, action, selected, close, clearHistory, clearing }: any) {
  const history = filter === 'resolved';
  const emptyTitle = history ? 'No resolved incidents' : filter === 'pending_review' ? 'No active incidents' : filter === 'acknowledged' ? 'No acknowledged incidents' : 'No outstanding incidents';
  const emptyDescription = history ? 'Resolved records will remain available here until you clear resolved history.' : 'Active and acknowledged incidents will appear here when generated by the safety rules.';
  const zone = selected?.metadata?.zone_name || selected?.metadata?.zone_id;
  const actionPending = selected ? actions[selected.incident_id] : undefined;
  return <>
    <div className="incident-view-switch" role="group" aria-label="Incident views">
      <button className={!history ? 'button primary-button' : 'button'} aria-pressed={!history} onClick={() => { setFilter('outstanding'); setOffset(0); }}>Outstanding</button>
      <button className={history ? 'button primary-button' : 'button'} aria-pressed={history} onClick={() => { setFilter('resolved'); setOffset(0); }}>Resolved history</button>
      {history && <button className="button danger-button" disabled={clearing || loading || Boolean(error)} onClick={clearHistory}>{clearing ? 'Clearing history…' : 'Clear resolved history'}</button>}
    </div>
    <div className="filter-bar"><div><label htmlFor="status-filter">{history ? 'HISTORY' : 'OUTSTANDING STATUS'}</label>{history
      ? <span className="incident-view-label">Resolved incidents</span>
      : <select id="status-filter" value={filter} onChange={event => { setFilter(event.target.value); setOffset(0); }}><option value="outstanding">All outstanding</option><option value="pending_review">Active</option><option value="acknowledged">Acknowledged</option></select>}
      </div><span className="filter-total">{error ? 'Count unavailable' : String(total) + (history ? ' resolved records' : ' outstanding records')}</span>
    </div>
    <section className="panel incident-panel"><div className="panel-head"><div><h2>{history ? 'Resolved history' : 'Outstanding incidents'}</h2><p>{history ? 'Persisted resolved events' : 'Active and acknowledged safety events'}</p></div><span className="pill muted-pill">{error ? 'COUNT UNAVAILABLE' : String(incidents?.length || 0) + ' ON THIS PAGE'}</span></div>
      {loading ? <div className="load-state"><LoaderCircle className="spin" size={18}/>Loading incidents…</div> : <IncidentTable rows={incidents} error={error} retry={retry} emptyTitle={emptyTitle} emptyDescription={emptyDescription} actions={actions} select={select} action={action}/>}
      <div className="pagination"><span>{error ? 'Records unavailable' : total ? (String(offset + 1) + '–' + String(Math.min(offset + 20, total)) + ' of ' + String(total)) : '0 records'}</span><div><button disabled={loading || Boolean(error) || offset === 0} onClick={() => setOffset(Math.max(0, offset - 20))}>Previous</button><button disabled={loading || Boolean(error) || offset + 20 >= total} onClick={() => setOffset(offset + 20)}>Next</button></div></div>
    </section>
    {selected && <div className="modal-backdrop" onClick={close}><div className="incident-detail" role="dialog" aria-modal="true" aria-label="Incident details" onClick={event => event.stopPropagation()}>
      <div className="panel-head"><div><div className="eyebrow">INCIDENT DETAILS</div><h2>{selected.event_type?.replaceAll('_', ' ')}</h2></div><button className="icon-button" aria-label="Close incident details" onClick={close}><X size={18}/></button></div>
      <dl>
        <dt>Incident ID</dt><dd>{selected.incident_id}</dd>
        <dt>Worker track</dt><dd>{selected.track_id ?? 'Unknown'}</dd>
        {zone && <><dt>Restricted zone</dt><dd>{zone}</dd></>}
        <dt>Severity</dt><dd><span className={'severity ' + selected.severity}>{selected.severity}</span></dd>
        <dt>Status</dt><dd><span className={'incident-status ' + selected.status}>{incidentStatusLabel(selected.status)}</span></dd>
        <dt>First observed</dt><dd>{incidentTimestamp(selected.occurred_at)}</dd>
        {selected.last_seen_at && <><dt>Last observed</dt><dd>{incidentTimestamp(selected.last_seen_at)}</dd></>}
        <dt>Occurrences</dt><dd>{selected.occurrence_count}</dd>
        {selected.acknowledged_at && <><dt>Acknowledged</dt><dd>{incidentTimestamp(selected.acknowledged_at)}</dd></>}
        {selected.resolved_at && <><dt>Resolved</dt><dd>{incidentTimestamp(selected.resolved_at)}</dd></>}
      </dl>
      <details><summary>Event metadata and history</summary><pre>{JSON.stringify({ metadata: selected.metadata || {}, events: selected.events || [] }, null, 2)}</pre></details>
      <div className="detail-actions">{selected.status === 'pending_review' && <button disabled={Boolean(actionPending)} className="button" onClick={() => action(selected.incident_id, 'acknowledge')}>{actionPending === 'acknowledge' ? 'Saving…' : 'Acknowledge'}</button>}{['pending_review', 'acknowledged'].includes(selected.status) && <button disabled={Boolean(actionPending)} className="button primary-button" onClick={() => action(selected.incident_id, 'resolve')}>{actionPending === 'resolve' ? 'Saving…' : 'Resolve incident'}</button>}</div>
    </div></div>}
  </>;
}function Configuration({ config, zones, loading, retry, save, saving, disabled, onSaved }: any) {
  const stored = (config?.ppe?.required_classes || []).join(',');
  const [selected, setSelected] = useState<string[]>(stored ? stored.split(',') : []);
  const [zoneId, setZoneId] = useState(''), [zoneName, setZoneName] = useState(''), [polygonText, setPolygonText] = useState(''), [zoneEnabled, setZoneEnabled] = useState(true), [severity, setSeverity] = useState<'amber' | 'red'>('red');
  const [description, setDescription] = useState(''), [editingZoneId, setEditingZoneId] = useState<string | null>(null);
  const [zoneSaving, setZoneSaving] = useState(false), [deletingZoneId, setDeletingZoneId] = useState<string | null>(null), [zoneMessage, setZoneMessage] = useState('');
  const polygon = parseZonePolygon(polygonText);
  const zoneItems = zones?.items || [];
  useEffect(() => setSelected(stored ? stored.split(',') : []), [stored]);
  const submit = (event: FormEvent) => { event.preventDefault(); void save(selected); };
  const resetZoneForm = () => {
    setEditingZoneId(null); setZoneId(''); setZoneName(''); setPolygonText(''); setZoneEnabled(true); setSeverity('red'); setDescription(''); setZoneMessage('');
  };
  const editZone = (zone: any) => {
    setEditingZoneId(zone.zone_id); setZoneId(zone.zone_id); setZoneName(zone.name); setPolygonText(JSON.stringify(zone.polygon));
    setZoneEnabled(zone.enabled); setSeverity(zone.severity); setDescription(zone.description || ''); setZoneMessage('');
  };
  const submitZone = async (event: FormEvent) => {
    event.preventDefault(); setZoneMessage('');
    if (!polygon.points) { setZoneMessage(polygon.error || 'Check polygon coordinates.'); return; }
    setZoneSaving(true);
    try {
      await api.saveZone({ zone_id: zoneId.trim(), name: zoneName.trim(), polygon: polygon.points, enabled: zoneEnabled, severity, description: description.trim() });
      await onSaved(); resetZoneForm(); setZoneMessage('Zone saved.');
    } catch (error) { setZoneMessage((error as Error).message); }
    finally { setZoneSaving(false); }
  };
  const deleteZone = async (id: string) => {
    if (!window.confirm(`Delete zone â€œ${zoneItems.find((zone: any) => zone.zone_id === id)?.name || id}â€?`)) return;
    setDeletingZoneId(id); setZoneMessage('');
    try {
      await api.deleteZone(id); await onSaved();
      if (editingZoneId === id) resetZoneForm();
      setZoneMessage('Zone deleted.');
    } catch (error) { setZoneMessage((error as Error).message); }
    finally { setDeletingZoneId(null); }
  };
  if (config === null) return <section className="panel config-card config-unavailable" aria-live="polite"><h2>{loading ? 'Loading configuration' : 'Configuration unavailable'}</h2><p>{loading ? 'PPE requirements and restricted zones are loading from the backend.' : 'The saved configuration could not be loaded. Retry before making changes.'}</p>{!loading && <button className="button" onClick={retry}>Retry</button>}</section>;
  return <div className="config-grid">
    <section className="panel config-card">
      <div className="panel-head"><div><h2>PPE requirements</h2><p>SELECT ONLY ITEMS REQUIRED FOR THIS SITE</p></div><ShieldCheck size={20}/></div>
      {!config?.ppe?.active && <div className="config-warning"><AlertTriangle size={16}/>Rules inactive. Compliance will remain indeterminate until one or more PPE classes are configured.</div>}
      <form onSubmit={submit}><div className="ppe-options">{PPE.map(name => <label key={name}><input type="checkbox" checked={selected.includes(name)} onChange={event => setSelected(current => event.target.checked ? [...current, name] : current.filter(item => item !== name))} disabled={disabled}/><span className="checkmark"><Check size={13}/></span><span><strong>{name.replace('_', ' ')}</strong><small>Evaluate {name.replace('_', ' ')} detection</small></span></label>)}</div><div className="form-foot"><small>{disabled ? 'Stop monitoring before changing rules.' : 'Changes apply to future monitoring sessions.'}</small><button className="button primary-button" disabled={saving || disabled}>{saving ? 'Savingâ€¦' : 'Save requirements'}</button></div></form>
    </section>
    <section className="panel config-card">
      <div className="panel-head"><div><h2>Restricted zones</h2><p>POLYGON COORDINATES NORMALIZED FROM 0 TO 1</p></div><AlertTriangle size={20}/></div>
      <div className={zones?.active ? 'zone-state active-zone' : 'zone-state'}><span className="zone-state-icon">{zones?.active ? <Check size={18}/> : <CircleHelp size={18}/>}</span><div><strong>{zones?.active ? 'Zone monitoring active' : 'Zone monitoring inactive'}</strong><small>{zones?.configured || 0} zone(s) configured Â· {zoneItems.filter((zone: any) => zone.enabled).length} enabled</small></div></div>
      <div className="zone-list" aria-label="Configured restricted zones">
        {zoneItems.length === 0 ? <p className="zone-empty">No zones configured. Add a restricted zone below.</p> : zoneItems.map((zone: any) => <article className="zone-entry" key={zone.zone_id}>
          <div className="zone-entry-copy"><strong>{zone.name}</strong><span>ID: <code>{zone.zone_id}</code></span></div>
          <div className="zone-badges"><span className={`zone-badge ${zone.enabled ? 'enabled' : 'disabled'}`}>{zone.enabled ? 'Enabled' : 'Disabled'}</span><span className={`severity ${zone.severity}`}>{zone.severity}</span></div>
          <div className="zone-actions"><button className="button" type="button" disabled={disabled || zoneSaving || deletingZoneId !== null} onClick={() => editZone(zone)}><Pencil size={14}/>Edit</button><button className="button danger-button" type="button" disabled={disabled || zoneSaving || deletingZoneId !== null} onClick={() => void deleteZone(zone.zone_id)}><Trash2 size={14}/>{deletingZoneId === zone.zone_id ? 'Deletingâ€¦' : 'Delete'}</button></div>
        </article>)}
      </div>
      <form className="zone-form" onSubmit={submitZone}>
        <div className="zone-form-title"><h3>{editingZoneId ? `Edit zone: ${editingZoneId}` : 'Add restricted zone'}</h3>{editingZoneId && <button className="button" type="button" onClick={resetZoneForm} disabled={disabled || zoneSaving}>Cancel edit</button>}</div>
        <label>Zone ID<input value={zoneId} onChange={event => setZoneId(event.target.value)} required maxLength={64} pattern="[A-Za-z0-9_.-]+" title="Use letters, numbers, underscore, period or hyphen." disabled={disabled || Boolean(editingZoneId)}/></label>
        <label>Name<input value={zoneName} onChange={event => setZoneName(event.target.value)} required maxLength={120} disabled={disabled}/></label>
        <label>Severity<select value={severity} onChange={event => setSeverity(event.target.value as 'amber' | 'red')} disabled={disabled}><option value="amber">Amber</option><option value="red">Red</option></select></label>
        <label>Polygon coordinates<textarea aria-describedby="polygon-help polygon-error" value={polygonText} onChange={event => setPolygonText(event.target.value)} required maxLength={8192} spellCheck={false} placeholder="[[0.1,0.1],[0.9,0.1],[0.9,0.9]]" disabled={disabled}/><small id="polygon-help">Enter 3â€“128 [x, y] points. Each coordinate must be between 0 and 1.</small></label>
        {polygon.error ? <p id="polygon-error" className="polygon-error" role="status">{polygon.error}</p> : <div className="polygon-preview" aria-label="Readable polygon coordinate preview"><strong>Coordinate preview Â· {polygon.points?.length} points</strong><ol>{polygon.points?.map(([x, y], index) => <li key={`${index}-${x}-${y}`}><span>Point {index + 1}</span><code>x {x} Â· y {y}</code></li>)}</ol></div>}
        <label>Description<input value={description} onChange={event => setDescription(event.target.value)} maxLength={500} disabled={disabled}/></label>
        <label className="zone-enable"><input type="checkbox" checked={zoneEnabled} onChange={event => setZoneEnabled(event.target.checked)} disabled={disabled}/> Enable this zone</label>
        <button className="button primary-button" disabled={disabled || zoneSaving || !polygon.points}>{zoneSaving ? 'Savingâ€¦' : editingZoneId ? 'Save zone changes' : 'Create zone'}</button>
        {zoneMessage && <small className={zoneMessage.includes('saved') || zoneMessage.includes('deleted') ? 'zone-message' : 'zone-error'} role="status">{zoneMessage}</small>}
      </form>
      <p className="help-copy">Changes are locked while monitoring is active and apply to later camera sessions.</p>
    </section>
    <div className="config-note"><CircleHelp size={17}/><span><strong>Camera and inference status are independent.</strong> An active browser camera does not imply the model is ready. The dashboard never treats missing inference data as compliant.</span></div>
  </div>;
}

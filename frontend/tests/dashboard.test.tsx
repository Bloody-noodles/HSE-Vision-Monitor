import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from '../src/App';
import { api } from '../src/services/api';

vi.mock('../src/services/api', () => ({
  WS_URL: 'ws://127.0.0.1:8000/ws/monitor',
  api: {
    health: vi.fn(), status: vi.fn(), camera: vi.fn(), start: vi.fn(), stop: vi.fn(), incidents: vi.fn(), incident: vi.fn(),
    acknowledge: vi.fn(), resolve: vi.fn(), clearResolvedIncidents: vi.fn(), statistics: vi.fn(), config: vi.fn(), savePpe: vi.fn(), saveZone: vi.fn(), deleteZone: vi.fn(), zones: vi.fn(),
  },
}));

const incident = { incident_id: 'inc-1', event_type: 'PPE_MISSING_HELMET', severity: 'red', status: 'pending_review', track_id: 7, occurred_at: '2026-12-17T10:00:00Z', occurrence_count: 1, metadata: {} };

class MockSocket {
  static OPEN = 1;
  static instances: MockSocket[] = [];
  readyState = 1;
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  sent: any[] = [];
  constructor(_url: string) { MockSocket.instances.push(this); }
  send(value: any) { this.sent.push(value); }
  close() { this.onclose?.(); }
  open() { this.onopen?.(); }
  message(value: any) { this.onmessage?.({ data: JSON.stringify(value) } as MessageEvent); }
}

function envelope(type: string, payload: any) { return { type, version: 1, payload }; }
function cameraStream(stop: () => void) {
  const track = { stop, addEventListener: vi.fn() };
  return { getTracks: () => [track], getVideoTracks: () => [track] };
}

beforeEach(() => {
  MockSocket.instances = [];
  vi.stubGlobal('WebSocket', MockSocket);
  vi.mocked(api.health).mockResolvedValue({ status: 'ok', database: 'ok', vision: 'configured' });
  vi.mocked(api.status).mockResolvedValue({ backend: 'ok', camera: { state: 'stopped' }, inference: { configured: true, device: 'cpu', model: 'YOLO11n local checkpoint' }, ppe_monitoring: { active: true }, zone_monitoring: { active: false } });
  vi.mocked(api.camera).mockResolvedValue({ state: 'stopped', camera_connected: false });
  vi.mocked(api.start).mockResolvedValue({ session_id: 'session-test', state: 'awaiting_capture_client', camera_connected: false });
  vi.mocked(api.stop).mockResolvedValue({ state: 'stopped', camera_connected: false });
  vi.mocked(api.incidents).mockResolvedValue({ total: 1, items: [incident] });
  vi.mocked(api.incident).mockResolvedValue(incident);
  vi.mocked(api.acknowledge).mockResolvedValue({ ...incident, status: 'acknowledged' });
  vi.mocked(api.resolve).mockResolvedValue({ ...incident, status: 'resolved' });
  vi.mocked(api.clearResolvedIncidents).mockResolvedValue({ deleted_count: 0 });
  vi.mocked(api.statistics).mockResolvedValue({ by_status: { pending_review: 1, acknowledged: 0 } });
  vi.mocked(api.config).mockResolvedValue({ ppe: { active: false, required_classes: [] }, zones: { active: false, items: [] } });
  vi.mocked(api.zones).mockResolvedValue({ active: false, configured: 0, items: [] });
});

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('HSE dashboard', () => {
  it('does not label inference unconfigured before status has loaded', async () => {
    vi.mocked(api.status).mockReturnValue(new Promise(() => {}));
    render(<App />);
    expect(await screen.findByText(/Checking inference status/)).toBeTruthy();
    expect(screen.queryByText('Inference not configured')).toBeNull();
  });

  it('keeps configuration unavailable and non-editable until saved settings load', async () => {
    vi.mocked(api.config).mockReturnValue(new Promise(() => {}));
    const user = userEvent.setup(); render(<App />);
    expect(await screen.findByText('Checking PPE requirements')).toBeTruthy();
    expect(screen.queryByText('PPE monitoring is not configured')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Configuration' }));
    expect(await screen.findByText('Loading configuration')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Save requirements' })).toBeNull();
    expect(screen.queryByText('No zones configured. Add a restricted zone below.')).toBeNull();
  });

  it('renders backend status, incident totals and inactive-rule warning from API data', async () => {
    render(<App />);
    expect(await screen.findByText('Operations overview')).toBeTruthy();
    expect(screen.getByText('PPE monitoring is not configured')).toBeTruthy();
    expect(screen.getByText('Backend connected')).toBeTruthy();
    expect(api.status).toHaveBeenCalled();
  });

  it('shows incident totals as loading or unavailable instead of implying zero counts', async () => {
    let rejectStatistics: (reason: Error) => void = () => {};
    vi.mocked(api.statistics).mockImplementation(() => new Promise((_resolve, reject) => { rejectStatistics = reject; }));
    render(<App />);
    const card = screen.getByText('OPEN INCIDENTS').closest('.metric');
    expect(card?.textContent).toContain('Loading');
    expect(card?.textContent).toContain('Loading incident summary');

    rejectStatistics(new Error('Incident summary request failed'));

    await screen.findByText('Incident summary request failed');
    expect(card?.textContent).toContain('Unavailable');
    expect(card?.textContent).toContain('Incident summary unavailable');
    expect(card?.textContent).not.toContain('0 pending');
  });

  it('surfaces failures from the scheduled dashboard refresh', async () => {
    const intervalSpy = vi.spyOn(window, 'setInterval');
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Configuration' }));
    const refreshTick = intervalSpy.mock.calls.find(([, delay]) => delay === 15000)?.[0];
    expect(typeof refreshTick).toBe('function');

    vi.mocked(api.health).mockRejectedValueOnce(new Error('Scheduled refresh failed'));
    await act(async () => { (refreshTick as () => void)(); });

    expect(await screen.findByText('Scheduled refresh failed')).toBeTruthy();
    intervalSpy.mockRestore();
  });

  it('does not report a compliance percentage before a current worker assessment exists', async () => {
    vi.mocked(api.config).mockResolvedValue({ ppe: { active: true, required_classes: ['helmet'] }, zones: { active: false, items: [] } });
    render(<App />);
    expect(await screen.findByText('PPE COMPLIANCE')).toBeTruthy();
    expect(document.querySelector('.metric-grid .metric:nth-child(2) > strong')?.textContent).toBe('Waiting');
    expect(document.querySelector('.metric-grid .metric:nth-child(2) > small')?.textContent).toBe('No current assessment');
  });

  it('loads a configured zone for editing and saves its severity and polygon', async () => {
    const zone = { zone_id: 'loading-bay', name: 'Loading bay', polygon: [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]], enabled: true, severity: 'amber', description: 'Dock entrance' };
    vi.mocked(api.zones).mockResolvedValue({ active: true, configured: 1, items: [zone] });
    vi.mocked(api.saveZone).mockResolvedValue(zone);
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Configuration' }));
    expect(await screen.findByText('Loading bay')).toBeTruthy();
    expect(screen.getByText('loading-bay')).toBeTruthy();
    expect(screen.getByText('Enabled')).toBeTruthy();
    expect(screen.getByText('amber')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Edit' }));
    expect(screen.getByLabelText('Zone ID')).toHaveProperty('value', 'loading-bay');
    expect(screen.getByLabelText('Name')).toHaveProperty('value', 'Loading bay');
    expect(screen.getByLabelText('Description')).toHaveProperty('value', 'Dock entrance');
    expect(screen.getByText(/Coordinate preview.*3 points/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Severity'), { target: { value: 'red' } });
    fireEvent.change(screen.getByLabelText(/Polygon coordinates/), { target: { value: '[[0.2,0.2],[0.7,0.2],[0.7,0.7],[0.2,0.7]]' } });
    await user.click(screen.getByRole('button', { name: 'Save zone changes' }));
    await waitFor(() => expect(api.saveZone).toHaveBeenCalledWith({ zone_id: 'loading-bay', name: 'Loading bay', polygon: [[0.2, 0.2], [0.7, 0.2], [0.7, 0.7], [0.2, 0.7]], enabled: true, severity: 'red', description: 'Dock entrance' }));
  });

  it('validates polygon coordinates and deletes a zone through the API', async () => {
    const zone = { zone_id: 'loading-bay', name: 'Loading bay', polygon: [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]], enabled: false, severity: 'red', description: '' };
    vi.mocked(api.zones).mockResolvedValue({ active: false, configured: 1, items: [zone] });
    vi.mocked(api.deleteZone).mockResolvedValue({ deleted: 'loading-bay' });
    vi.stubGlobal('confirm', vi.fn(() => true));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Configuration' }));
    await user.click(await screen.findByRole('button', { name: 'Edit' }));
    fireEvent.change(screen.getByLabelText(/Polygon coordinates/), { target: { value: '[[0,0],[1,1]]' } });
    expect(await screen.findByText('Use between 3 and 128 [x, y] coordinate pairs.')).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Save zone changes' }) as HTMLButtonElement).disabled).toBe(true);
    await user.click(screen.getByRole('button', { name: 'Cancel edit' }));
    await user.click(screen.getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(api.deleteZone).toHaveBeenCalledWith('loading-bay'));
  });

  it('removes a deleted zone after refresh and keeps it absent on subsequent loads', async () => {
    const zone = { zone_id: 'loading-bay', name: 'Loading bay', polygon: [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]], enabled: true, severity: 'amber', description: '' };
    let savedZones = [zone];
    vi.mocked(api.zones).mockImplementation(async () => ({ active: savedZones.some(item => item.enabled), configured: savedZones.length, items: [...savedZones] }));
    vi.mocked(api.deleteZone).mockImplementation(async id => {
      savedZones = savedZones.filter(item => item.zone_id !== id);
      return { deleted: id };
    });
    vi.stubGlobal('confirm', vi.fn(() => true));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Configuration' }));
    expect(await screen.findByText('Loading bay')).toBeTruthy();

    await user.click(screen.getByRole('button', { name: 'Delete' }));

    await waitFor(() => expect(screen.queryByText('Loading bay')).toBeNull());
    expect(await screen.findByText('Zone deleted.')).toBeTruthy();
    expect(api.zones).toHaveBeenCalledTimes(2);
    expect(await api.zones()).toEqual({ active: false, configured: 0, items: [] });
  });

  it('keeps a zone visible when its deletion request fails', async () => {
    const zone = { zone_id: 'loading-bay', name: 'Loading bay', polygon: [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]], enabled: true, severity: 'amber', description: '' };
    vi.mocked(api.zones).mockResolvedValue({ active: true, configured: 1, items: [zone] });
    vi.mocked(api.deleteZone).mockRejectedValue(new Error('409 stop monitoring before changing zone configuration'));
    vi.stubGlobal('confirm', vi.fn(() => true));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Configuration' }));
    expect(await screen.findByText('Loading bay')).toBeTruthy();

    await user.click(screen.getByRole('button', { name: 'Delete' }));

    expect(await screen.findByText('409 stop monitoring before changing zone configuration')).toBeTruthy();
    expect(screen.getByText('Loading bay')).toBeTruthy();
    expect(api.zones).toHaveBeenCalledTimes(1);
  });

  it('filters the incident view, opens detail, and acknowledges an incident', async () => {
    let persistedIncident = { ...incident };
    vi.mocked(api.incidents).mockImplementation(query => {
      const requestedStatus = query.match(/status=([^&]+)/)?.[1];
      const visible = !requestedStatus || (requestedStatus === 'outstanding'
        ? ['pending_review', 'acknowledged'].includes(persistedIncident.status)
        : persistedIncident.status === requestedStatus);
      return Promise.resolve({ total: visible ? 1 : 0, items: visible ? [persistedIncident] : [] });
    });
    vi.mocked(api.acknowledge).mockImplementation(async () => {
      persistedIncident = { ...persistedIncident, status: 'acknowledged' };
      return persistedIncident;
    });
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    expect(await screen.findByText('PPE MISSING HELMET')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('OUTSTANDING STATUS'), { target: { value: 'pending_review' } });
    await waitFor(() => expect(api.incidents).toHaveBeenCalledWith(expect.stringContaining('status=pending_review')));
    await user.click(screen.getByText('PPE MISSING HELMET'));
    await waitFor(() => expect(api.incident).toHaveBeenCalledWith('inc-1'));
    const acknowledgeButtons = screen.getAllByRole('button', { name: 'Acknowledge' });
    await user.click(acknowledgeButtons[acknowledgeButtons.length - 1]);
    await waitFor(() => expect(api.acknowledge).toHaveBeenCalledWith('inc-1'));
    expect(await screen.findByText('No active incidents')).toBeTruthy();
    expect(screen.getAllByText('Acknowledged').length).toBeGreaterThan(0);
    await user.selectOptions(screen.getByLabelText('OUTSTANDING STATUS'), 'acknowledged');
    expect((await screen.findAllByText('PPE MISSING HELMET')).length).toBeGreaterThan(0);
    expect(screen.getAllByText('Acknowledged').length).toBeGreaterThan(0);
  });

  it('shows outstanding recent incidents after returning to Overview', async () => {
    const outstandingIncident = { ...incident };
    vi.mocked(api.incidents).mockImplementation(query => {
      const requestedStatus = query.match(/status=([^&]+)/)?.[1];
      const visible = !requestedStatus || requestedStatus === 'outstanding' || outstandingIncident.status === requestedStatus;
      return Promise.resolve({ total: visible ? 1 : 0, items: visible ? [outstandingIncident] : [] });
    });
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    await user.selectOptions(screen.getByLabelText('OUTSTANDING STATUS'), 'pending_review');
    expect(await screen.findByText('PPE MISSING HELMET')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Overview' }));
    expect(await screen.findByText('PPE MISSING HELMET')).toBeTruthy();
    expect(screen.getAllByText('Active').length).toBeGreaterThan(0);
  });

  it('refreshes persisted incident counts after a live incident event', async () => {
    let pendingCount = 0;
    vi.mocked(api.statistics).mockImplementation(async () => ({ by_status: { pending_review: pendingCount, acknowledged: 0 } }));
    const stopTrack = vi.fn();
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(cameraStream(stopTrack)) } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    await waitFor(() => expect(MockSocket.instances.length).toBe(1));
    const socket = MockSocket.instances[0]; socket.open();
    socket.message(envelope('camera_attached', { state: 'connected', camera_connected: true }));
    pendingCount = 2;
    socket.message(envelope('incident', { ...incident, incident_id: 'inc-live' }));
    await waitFor(() => expect(api.statistics.mock.calls.length).toBeGreaterThan(1));
    await user.click(screen.getByRole('button', { name: 'Overview' }));
    expect(document.querySelector('.metric-grid .metric:nth-child(3) > strong')?.textContent).toBe('2');
    expect(document.querySelector('.metric-grid .metric:nth-child(3) > small')?.textContent).toContain('2 pending');
    await user.click(screen.getByRole('button', { name: 'Stop monitoring' }));
  });

  it('shows a newly published incident in the live feed without waiting for a manual refresh', async () => {
    vi.mocked(api.incidents).mockResolvedValue({ total: 0, items: [] });
    const stopTrack = vi.fn();
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(cameraStream(stopTrack)) } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    await waitFor(() => expect(MockSocket.instances.length).toBe(1));
    const socket = MockSocket.instances[0]; socket.open();
    socket.message(envelope('camera_attached', { state: 'connected', camera_connected: true }));
    await user.click(screen.getByRole('button', { name: 'Incidents' }));
    await screen.findByText('No outstanding incidents');
    vi.mocked(api.incidents).mockReturnValue(new Promise(() => {}));

    socket.message(envelope('incident', {
      ...incident,
      incident_id: 'inc-live-gloves',
      event_type: 'PPE_MISSING_GLOVES',
      metadata: { ppe_item: 'gloves', track_id: 7 },
    }));

    expect(await screen.findByText('PPE MISSING GLOVES')).toBeTruthy();
    expect(screen.getAllByText('Active').length).toBeGreaterThan(0);
    expect(screen.getByText('1 outstanding records')).toBeTruthy();
  });

  it('keeps the persisted incident status visible when an action fails', async () => {
    vi.mocked(api.acknowledge).mockRejectedValue(new Error('503 incident store unavailable'));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    await user.click(await screen.findByText('PPE MISSING HELMET'));
    const incidentListRequestCount = vi.mocked(api.incidents).mock.calls.length;
    const acknowledgeButtons = await screen.findAllByRole('button', { name: 'Acknowledge' });
    await user.click(acknowledgeButtons[acknowledgeButtons.length - 1]);
    expect(await screen.findByText('Incident update was not confirmed: 503 incident store unavailable')).toBeTruthy();
    expect(screen.getAllByText('Active').length).toBeGreaterThan(0);
    expect(api.incidents).toHaveBeenCalledTimes(incidentListRequestCount);
  });

  it('resolves an acknowledged incident from the persisted backend response', async () => {
    let persistedIncident = { ...incident, status: 'acknowledged' };
    vi.mocked(api.incidents).mockImplementation(query => {
      const requestedStatus = query.match(/status=([^&]+)/)?.[1];
      const visible = !requestedStatus || (requestedStatus === 'outstanding'
        ? ['pending_review', 'acknowledged'].includes(persistedIncident.status)
        : persistedIncident.status === requestedStatus);
      return Promise.resolve({ total: visible ? 1 : 0, items: visible ? [persistedIncident] : [] });
    });
    vi.mocked(api.resolve).mockImplementation(async () => {
      persistedIncident = { ...persistedIncident, status: 'resolved' };
      return persistedIncident;
    });
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    await user.selectOptions(screen.getByLabelText('OUTSTANDING STATUS'), 'acknowledged');
    await user.click(await screen.findByText('PPE MISSING HELMET'));
    const resolveButtons = await screen.findAllByRole('button', { name: 'Resolve incident' });
    await user.click(resolveButtons[resolveButtons.length - 1]);
    await waitFor(() => expect(api.resolve).toHaveBeenCalledWith('inc-1'));
    expect(await screen.findByText('Resolved')).toBeTruthy();
    expect(await screen.findByText('No acknowledged incidents')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Resolved history' }));
    expect((await screen.findAllByText('PPE MISSING HELMET')).length).toBeGreaterThan(0);
  });

  it('shows resolved history separately and requires confirmation before clearing it', async () => {
    const resolvedIncident = { ...incident, status: 'resolved' };
    let resolvedExists = true;
    vi.mocked(api.incidents).mockImplementation(async query => {
      const requestedStatus = query.match(/status=([^&]+)/)?.[1];
      const visible = requestedStatus === 'resolved' && resolvedExists;
      return { total: visible ? 1 : 0, items: visible ? [resolvedIncident] : [] };
    });
    const confirm = vi.fn(() => false);
    vi.stubGlobal('confirm', confirm);
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    expect(await screen.findByText('No outstanding incidents')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Resolved history' }));
    expect(await screen.findByText('PPE MISSING HELMET')).toBeTruthy();

    await user.click(screen.getByRole('button', { name: 'Clear resolved history' }));
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining('Permanently delete'));
    expect(api.clearResolvedIncidents).not.toHaveBeenCalled();

    confirm.mockReturnValue(true);
    vi.mocked(api.clearResolvedIncidents).mockImplementation(async () => {
      resolvedExists = false;
      return { deleted_count: 1 };
    });
    await user.click(screen.getByRole('button', { name: 'Clear resolved history' }));
    expect(await screen.findByText('No resolved incidents')).toBeTruthy();
    expect(await screen.findByText('1 resolved incident deleted.')).toBeTruthy();
    expect(api.incidents).toHaveBeenCalledWith(expect.stringContaining('status=resolved'));
  });

  it('shows an explicit empty state when resolved history has no records', async () => {
    vi.mocked(api.incidents).mockResolvedValue({ total: 0, items: [] });
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    expect(await screen.findByText('No outstanding incidents')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Resolved history' }));
    expect(await screen.findByText('No resolved incidents')).toBeTruthy();
  });

  it('keeps persisted resolved records visible when clearing history fails', async () => {
    const resolvedIncident = { ...incident, status: 'resolved' };
    vi.mocked(api.incidents).mockImplementation(async query => {
      const visible = query.includes('status=resolved');
      return { total: visible ? 1 : 0, items: visible ? [resolvedIncident] : [] };
    });
    vi.stubGlobal('confirm', vi.fn(() => true));
    vi.mocked(api.clearResolvedIncidents).mockRejectedValue(new Error('503 delete unavailable'));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    await user.click(screen.getByRole('button', { name: 'Resolved history' }));
    expect(await screen.findByText('PPE MISSING HELMET')).toBeTruthy();

    await user.click(screen.getByRole('button', { name: 'Clear resolved history' }));
    expect(await screen.findByText('Resolved history was not cleared: 503 delete unavailable')).toBeTruthy();
    expect(screen.getByText('PPE MISSING HELMET')).toBeTruthy();
  });

  it('shows an incident-list error with retry instead of an empty state', async () => {
    vi.mocked(api.incidents).mockRejectedValueOnce(new Error('503 incident store unavailable'));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Incidents' }));
    expect(await screen.findByText('Incident records unavailable')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('PPE MISSING HELMET')).toBeTruthy();
  });

  it('attaches a browser session, renders socket detections and marks updates stale after disconnect', async () => {
    const stopTrack = vi.fn();
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(cameraStream(stopTrack)) } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as any);
    let snapshotId = 0;
    const mockUrl = class extends URL {} as typeof URL & { createObjectURL: () => string; revokeObjectURL: () => void };
    mockUrl.createObjectURL = vi.fn(() => `blob:snapshot-${++snapshotId}`);
    mockUrl.revokeObjectURL = vi.fn();
    vi.stubGlobal('URL', mockUrl);
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(callback => callback({ arrayBuffer: async () => Uint8Array.from([255, 216, 1, 255, 217]).buffer } as Blob));
    const intervalSpy = vi.spyOn(window, 'setInterval');
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    expect(screen.getByTestId('live-camera-preview')).toBeTruthy();
    await waitFor(() => expect(MockSocket.instances.length).toBe(1));
    const socket = MockSocket.instances[0]; socket.open();
    expect(JSON.parse(socket.sent[0])).toEqual(envelope('attach_camera', { session_id: 'session-test' }));
    socket.message(envelope('camera_attached', { state: 'connected', camera_connected: true }));
    expect(screen.getByTestId('live-camera-preview')).toBeTruthy();
    await waitFor(() => expect(screen.getByTestId('camera-runtime-state').textContent).toContain('Camera connected'));
    expect(screen.getByTestId('inference-runtime-state').textContent).toContain('Waiting for first result');
    expect(document.querySelector('.metric-grid .metric:nth-child(4) > strong')?.textContent).toBe('Waiting for result');
    Object.defineProperty(screen.getByTestId('live-camera-preview'), 'videoWidth', { configurable: true, value: 640 });
    Object.defineProperty(screen.getByTestId('live-camera-preview'), 'videoHeight', { configurable: true, value: 360 });
    const frameTick = intervalSpy.mock.calls.find(([, delay]) => delay === 100)?.[0] as (() => void) | undefined;
    const frameIntervalIndex = intervalSpy.mock.calls.findIndex(([, delay]) => delay === 100);
    const frameTimerId = intervalSpy.mock.results[frameIntervalIndex]?.value as number | undefined;
    expect(frameTick).toBeTypeOf('function');
    await act(async () => { frameTick?.(); await Promise.resolve(); await Promise.resolve(); });
    await waitFor(() => expect(socket.sent.length).toBe(2));
    socket.message(envelope('frame_result', { session_id: 'session-test', sequence: 1, status: 'processed', processed_at: new Date().toISOString() }));
    await act(async () => { frameTick?.(); await Promise.resolve(); await Promise.resolve(); });
    if (frameTimerId !== undefined) window.clearInterval(frameTimerId);
    await waitFor(() => expect(socket.sent.length).toBe(3));
    expect(mockUrl.createObjectURL).toHaveBeenCalledTimes(2);
    await waitFor(() => expect(screen.getByTestId('inference-stale-indicator').textContent).toContain('Inference response pending'));
    await act(async () => {
      socket.message(envelope('frame_result', { session_id: 'session-test', sequence: 2, status: 'processed', processed_at: new Date().toISOString() }));
      socket.message(envelope('detections', { session_id: 'session-test', sequence: 1, processed_at: new Date().toISOString(), detections: [{ class_name: 'helmet', confidence: 0.94, bbox_xyxy: [10, 20, 100, 140], track_id: null }] }));
      socket.message(envelope('compliance', { session_id: 'session-test', sequence: 1, workers: [{ track_id: 7, state: 'compliant', required_items: ['helmet'], items: {} }] }));
    });
    await screen.findByTestId('inference-snapshot');
    expect(screen.getByTestId('detection-overlay').textContent).toMatch(/helmet\s+94\.0%/i);
    expect((screen.getByTestId('inference-snapshot').querySelector('img') as HTMLImageElement).src).toContain('blob:snapshot-1');
    expect(screen.getByTestId('live-camera-preview')).toBeTruthy();
    await waitFor(() => expect(screen.queryByTestId('inference-stale-indicator')).toBeNull());
    expect(screen.getByText('Worker #7')).toBeTruthy();
    await act(async () => { socket.message(envelope('detections', { session_id: 'session-test', sequence: 0, processed_at: new Date().toISOString(), detections: [{ class_name: 'person', confidence: 0.99, bbox_xyxy: [0, 0, 20, 20] }] })); });
    expect(screen.getByText((_, element) => element?.classList.contains('detection-item') && /helmet\s+94\.0%/i.test(element.textContent || ''))).toBeTruthy();
    expect(screen.queryByText(/person\s+99%/i)).toBeNull();
    await act(async () => { socket.message(envelope('detections', { session_id: 'session-test', sequence: 2, processed_at: new Date().toISOString(), detections: [] })); });
    await waitFor(() => expect((screen.getByTestId('inference-snapshot').querySelector('img') as HTMLImageElement).src).toContain('blob:snapshot-2'));
    await waitFor(() => expect(document.querySelector('.detection-summary')?.textContent).toContain('No objects detected in the latest frame.'));
    expect(screen.queryByText(/helmet\s+94%/i)).toBeNull();
    socket.onclose?.();
    expect(await screen.findByText('Connection lost - reconnecting')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Stop monitoring' }));
    expect(stopTrack).toHaveBeenCalled(); expect(api.stop).toHaveBeenCalled();
  });

  it('distinguishes an unavailable inference connection from a valid empty frame', async () => {
    const stopTrack = vi.fn();
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(cameraStream(stopTrack)) } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as any);
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    await waitFor(() => expect(MockSocket.instances.length).toBe(1));
    const socket = MockSocket.instances[0]; socket.open();
    socket.message(envelope('camera_attached', { state: 'connected', camera_connected: true }));
    socket.message(envelope('error', { code: 'inference_unavailable', detail: 'inference is not configured' }));
    expect(await screen.findByText('inference is not configured', { selector: 'small' })).toBeTruthy();
    expect(screen.getByTestId('inference-runtime-state').textContent).toContain('Unavailable');
    expect(screen.getByTestId('inference-stale-indicator').textContent).toBe('Inference unavailable');
    expect(screen.getByTestId('live-camera-preview')).toBeTruthy();
    expect(screen.queryByText('Inference not configured')).toBeNull();
    expect(screen.queryByText('No objects detected in the latest frame.')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Stop monitoring' }));
  });

  it('reports camera attach errors separately from inference configuration', async () => {
    const stopTrack = vi.fn();
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(cameraStream(stopTrack)) } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as any);
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    await waitFor(() => expect(MockSocket.instances.length).toBe(1));
    const socket = MockSocket.instances[0]; socket.open();
    socket.message(envelope('error', { code: 'camera_unavailable', detail: 'camera session is unavailable' }));
    expect(await screen.findByText('Camera connection unavailable')).toBeTruthy();
    expect(screen.getByTestId('live-camera-preview')).toBeTruthy();
    expect(screen.getByTestId('inference-runtime-state').textContent).toContain('Camera unavailable');
    expect(screen.queryByText('Inference not configured')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Stop monitoring' }));
  });

  it('stops reconnecting an expired backend session and tells the operator to restart monitoring', async () => {
    const stopTrack = vi.fn();
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(cameraStream(stopTrack)) } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    await waitFor(() => expect(MockSocket.instances.length).toBe(1));
    const socket = MockSocket.instances[0]; socket.open();
    socket.message(envelope('error', { code: 'invalid_session', detail: 'camera session is not active' }));
    expect(await screen.findByText('Session expired - restart monitoring')).toBeTruthy();
    expect(screen.getByTestId('live-camera-preview')).toBeTruthy();
    expect(screen.getByText('The backend monitoring session expired. Stop and start monitoring to reconnect.')).toBeTruthy();
    expect(socketStateText()).toBe('Session expired');
    expect(stopTrack).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: 'Stop monitoring' }));
    expect(stopTrack).toHaveBeenCalled();
  });

  it('explains camera permission denial without opening a backend session', async () => {
    const denied = Object.assign(new Error('Permission denied'), { name: 'NotAllowedError' });
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockRejectedValue(denied) } });
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    expect((await screen.findByRole('alert')).textContent).toContain('Camera access was blocked. Allow camera access in the browser, then try again.');
    expect(api.start).not.toHaveBeenCalled();
  });

  it('shows a stopping state and locks configuration until the stop request finishes', async () => {
    let resolveStop: (value: any) => void = () => {};
    vi.mocked(api.stop).mockImplementation(() => new Promise(resolve => { resolveStop = resolve; }));
    const stopTrack = vi.fn();
    vi.stubGlobal('navigator', { ...navigator, mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(cameraStream(stopTrack)) } });
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', { name: 'Live Monitoring' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring' }));
    await user.click(await screen.findByRole('button', { name: 'Stop monitoring' }));
    expect((await screen.findByRole('button', { name: 'Stopping...' })).disabled).toBe(true);
    await user.click(screen.getByRole('button', { name: 'Configuration' }));
    expect((screen.getByRole('button', { name: 'Save requirements' }) as HTMLButtonElement).disabled).toBe(true);
    resolveStop({ state: 'stopped', camera_connected: false });
  });
});

function socketStateText() {
  return document.querySelector('.monitor-panel .pill')?.textContent?.trim() || '';
}

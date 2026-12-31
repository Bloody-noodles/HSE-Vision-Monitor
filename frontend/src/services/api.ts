const API = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';
export const WS_URL = API.replace(/^http/, 'ws') + '/ws/monitor';
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, { headers: { 'Content-Type': 'application/json', ...init?.headers }, ...init });
  if (!response.ok) { let message = `${response.status} ${response.statusText}`; try { const body = await response.json(); message = body.detail || message; } catch {} throw new Error(message); }
  return response.json() as Promise<T>;
}
export const api = {
  health: () => request<any>('/api/health'), status: () => request<any>('/api/status'), camera: () => request<any>('/api/camera/status'),
  start: () => request<any>('/api/camera/start', { method: 'POST', body: JSON.stringify({ source: 'browser' }) }),
  stop: () => request<any>('/api/camera/stop', { method: 'POST' }),
  incidents: (query = 'status=outstanding&limit=20&offset=0') => request<any>(`/api/incidents?${query}`),
  incident: (id: string) => request<any>(`/api/incidents/${id}`),
  clearResolvedIncidents: () => request<{ deleted_count: number }>('/api/incidents/resolved', { method: 'DELETE' }),
  acknowledge: (id: string) => request<any>(`/api/incidents/${id}/acknowledge`, { method: 'POST', body: '{}' }),
  resolve: (id: string) => request<any>(`/api/incidents/${id}/resolve`, { method: 'POST', body: '{}' }),
  statistics: () => request<any>('/api/statistics'), config: () => request<any>('/api/config'),
  savePpe: (classes: string[]) => request<any>('/api/config/ppe', { method: 'PUT', body: JSON.stringify({ required_classes: classes }) }),
  saveZone: (zone: any) => request<any>('/api/zones', { method: 'POST', body: JSON.stringify(zone) }),
  deleteZone: (id: string) => request<any>(`/api/zones/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  zones: () => request<any>('/api/zones'),
};

import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import DetectionOverlay from '../src/components/DetectionOverlay';
import { detectionBox, formatConfidence, isNewerSequence } from '../src/services/detectionOverlay';

describe('detection overlay', () => {
  it('renders backend coordinates in the source frame coordinate system with its class and confidence', () => {
    const detection = { class_name: 'safety_vest', confidence: 0.876, bbox_xyxy: [100, 50, 500, 350] as [number, number, number, number], track_id: 4 };
    const { getByTestId, rerender, queryByTestId } = render(<DetectionOverlay detections={[detection]} frameWidth={1280} frameHeight={720} />);
    expect(getByTestId('detection-overlay').getAttribute('viewBox')).toBe('0 0 1280 720');
    expect(getByTestId('detection-overlay').getAttribute('preserveAspectRatio')).toBe('xMidYMid meet');
    const [box] = screen.getAllByTestId('detection-box');
    const rect = box.querySelector('rect[fill="none"]');
    expect(rect?.getAttribute('x')).toBe('100');
    expect(rect?.getAttribute('y')).toBe('50');
    expect(rect?.getAttribute('width')).toBe('400');
    expect(rect?.getAttribute('height')).toBe('300');
    expect(screen.getByText('safety vest 87.6% · #4')).toBeTruthy();
    rerender(<DetectionOverlay detections={[]} frameWidth={1280} frameHeight={720} />);
    expect(queryByTestId('detection-overlay')).toBeNull();
  });

  it('rejects invalid boxes and clips valid coordinates to the image edge', () => {
    expect(detectionBox({ class_name: 'helmet', confidence: 0.9, bbox_xyxy: [20, 20, 10, 30] }, 640, 480)).toBeNull();
    expect(detectionBox({ class_name: 'helmet', confidence: 0.9, bbox_xyxy: [-5, 10, 650, 40] }, 640, 480)).toMatchObject({ x: 0, y: 10, width: 640, height: 30 });
  });

  it('only accepts strictly newer integer frame sequences', () => {
    expect(isNewerSequence(12, 11)).toBe(true);
    expect(isNewerSequence(11, 11)).toBe(false);
    expect(isNewerSequence(10, 11)).toBe(false);
    expect(isNewerSequence('12', 11)).toBe(false);
  });

  it('formats confidence consistently without rounding away detector precision', () => {
    expect(formatConfidence(0.876)).toBe('87.6%');
  });
});

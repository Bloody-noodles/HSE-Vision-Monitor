export interface FrameHeader {
  session_id: string;
  sequence: number;
  captured_at: string;
  width: number;
  height: number;
}
export declare const MAX_WIDTH: number;
export declare const MAX_HEIGHT: number;
export declare const MAX_JPEG_BYTES: number;
export declare function encodeFramePacket(header: FrameHeader, jpeg: Uint8Array): Uint8Array;
export declare function fitDimensions(width: number, height: number): { width: number; height: number };

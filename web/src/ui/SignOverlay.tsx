import { useEffect, useRef, useState } from 'react';
import type { RecognitionFrame } from '../camera/useWebRecognition';
import type { Box } from '../ml/letterbox';
import { captionLines, placeLabel, previewBox } from './previewGeometry';
import { colors } from './theme';
import { signCaption } from '../ml/signs';

export function SignOverlay({
  frame,
  mirrored,
  fit,
}: {
  frame: RecognitionFrame | null;
  mirrored: boolean;
  fit: 'cover' | 'contain';
}) {
  const svg = useRef<SVGSVGElement | null>(null);
  const [view, setView] = useState({ width: 0, height: 0, reserved: null as Box | null });
  useEffect(() => {
    const target = svg.current;
    if (!target) return;
    const resized = () => {
      const bounds = target.getBoundingClientRect();
      const status = target.parentElement?.querySelector('.frame-status')?.getBoundingClientRect();
      setView({
        width: bounds.width,
        height: bounds.height,
        reserved: status
          ? {
              x1: status.left - bounds.left,
              y1: status.top - bounds.top,
              x2: status.right - bounds.left,
              y2: status.bottom - bounds.top,
            }
          : null,
      });
    };
    const observer = new ResizeObserver(resized);
    observer.observe(target);
    const status = target.parentElement?.querySelector('.frame-status');
    if (status) observer.observe(status);
    resized();
    return () => observer.disconnect();
  }, []);
  const projected =
    frame && view.width > 0 && view.height > 0
      ? frame.signs.map((sign, index) => ({
          sign,
          index,
          box: previewBox(sign.box, frame.frame, view, mirrored, fit),
        }))
      : [];
  const occupied: Box[] = [
    ...(view.reserved ? [view.reserved] : []),
    ...projected.map((mark) => mark.box),
  ];
  const marks = projected.flatMap(({ sign, index, box }) => {
    if (
      box.x2 <= box.x1 ||
      box.y2 <= box.y1 ||
      box.x2 <= 0 ||
      box.y2 <= 0 ||
      box.x1 >= view.width ||
      box.y1 >= view.height
    )
      return [];
    const label = sign.classes[0]?.label ?? 'Unknown';
    const maxWidth = Math.min(176, (view.width - 6) / 2);
    const lines = captionLines(
      `${index + 1}. ${signCaption(label)}`,
      Math.max(1, Math.floor((maxWidth - 12) / 7.2)),
    );
    const size = {
      width: Math.max(...lines.map((line) => line.length)) * 7.2 + 12,
      height: lines.length * 14 + 10,
    };
    const badge = placeLabel(box, occupied, view, size);
    if (badge) occupied.push(badge);
    return [{ id: sign.id, label, lines, box, badge }];
  });
  return (
    <svg
      ref={svg}
      className="sign-overlay"
      aria-hidden="true"
      viewBox={`0 0 ${view.width || 1} ${view.height || 1}`}
    >
      {marks.map(({ id, box, badge }) => (
        <g key={`box:${id}`} data-sign-id={id}>
          <rect
            className="sign-box"
            x={box.x1}
            y={box.y1}
            width={box.x2 - box.x1}
            height={box.y2 - box.y1}
            fill="none"
            stroke={colors.accent}
            strokeWidth="1.5"
          />
          {badge && (
            <line
              x1={(badge.x1 + badge.x2) / 2}
              y1={(badge.y1 + badge.y2) / 2}
              x2={box.x1}
              y2={box.y1}
              stroke={colors.accent}
              strokeWidth="2.5"
              opacity="0.9"
            />
          )}
        </g>
      ))}
      {marks.map(
        ({ id, label, lines, badge }) =>
          badge && (
            <g key={`badge:${id}`}>
              <title>{label}</title>
              <rect
                className="sign-caption"
                x={badge.x1}
                y={badge.y1}
                width={badge.x2 - badge.x1}
                height={badge.y2 - badge.y1}
                rx="3"
                fill={colors.accent}
              />
              <text
                x={badge.x1 + 6}
                y={badge.y1 + 6}
                textAnchor="start"
                dominantBaseline="hanging"
                fill={colors.accentDark}
                fontSize="12"
                fontWeight="700"
                fontFamily="monospace"
              >
                {lines.map((line, index) => (
                  <tspan key={index} x={badge.x1 + 6} dy={index ? 14 : 0}>
                    {line}
                  </tspan>
                ))}
              </text>
            </g>
          ),
      )}
    </svg>
  );
}

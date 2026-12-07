import { useEffect, useRef, useState } from 'react';
import type { RecognitionFrame } from '../camera/useWebRecognition';
import type { Box } from '../ml/letterbox';
import { placeBadge, previewBox } from './previewGeometry';
import { colors } from './theme';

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
  const [view, setView] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const target = svg.current;
    if (!target) return;
    const resized = () => {
      const { width, height } = target.getBoundingClientRect();
      setView({ width, height });
    };
    const observer = new ResizeObserver(resized);
    observer.observe(target);
    resized();
    return () => observer.disconnect();
  }, []);
  const occupied: Box[] = [];
  const marks =
    view.width > 0 && view.height > 0
      ? (frame?.signs ?? []).flatMap((sign, index) => {
          const box = previewBox(sign.box, frame!.frame, view, mirrored, fit);
          if (
            box.x2 <= box.x1 ||
            box.y2 <= box.y1 ||
            box.x2 <= 0 ||
            box.y2 <= 0 ||
            box.x1 >= view.width ||
            box.y1 >= view.height
          )
            return [];
          const badge = placeBadge(box, occupied, view);
          if (badge) occupied.push(badge);
          return [{ id: sign.id, number: index + 1, box, badge }];
        })
      : [];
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
              x1={badge.x1 + 10}
              y1={badge.y1 + 10}
              x2={box.x1}
              y2={box.y1}
              stroke={colors.accent}
              strokeWidth="1"
              opacity="0.6"
            />
          )}
        </g>
      ))}
      {marks.map(
        ({ id, number, badge }) =>
          badge && (
            <g key={`badge:${id}`}>
              <rect x={badge.x1} y={badge.y1} width="20" height="20" rx="3" fill={colors.accent} />
              <text
                x={badge.x1 + 10}
                y={badge.y1 + 10}
                textAnchor="middle"
                dominantBaseline="central"
                fill={colors.accentDark}
                fontSize="12"
                fontWeight="700"
              >
                {number}
              </text>
            </g>
          ),
      )}
    </svg>
  );
}

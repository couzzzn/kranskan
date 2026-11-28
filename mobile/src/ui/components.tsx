import Ionicons from '@expo/vector-icons/Ionicons';
import type { ComponentProps, ReactNode } from 'react';
import { Pressable, StyleSheet, Text, View, type StyleProp, type ViewStyle } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { colors } from './theme';

export type IconName = ComponentProps<typeof Ionicons>['name'];

export function Action({
  label,
  onPress,
  icon,
  primary,
  disabled,
  selected,
  compact,
  style,
}: {
  label: string;
  onPress: () => void;
  icon?: IconName;
  primary?: boolean;
  disabled?: boolean;
  selected?: boolean;
  compact?: boolean;
  style?: StyleProp<ViewStyle>;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ disabled, selected }}
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [
        styles.action,
        primary && styles.primary,
        selected && styles.selected,
        compact && styles.compact,
        style,
        (pressed || disabled) && styles.dim,
      ]}
    >
      {icon && <Ionicons name={icon} size={19} color={primary ? colors.accentDark : colors.ink} />}
      {!compact && (
        <Text style={[styles.actionLabel, primary && styles.primaryLabel]}>{label}</Text>
      )}
    </Pressable>
  );
}

export function Screen({ children }: { children: ReactNode }) {
  return (
    <SafeAreaView style={styles.screen} edges={['bottom', 'left', 'right']}>
      {children}
    </SafeAreaView>
  );
}

export function Intro({ title, detail }: { title: string; detail?: string }) {
  return (
    <View style={styles.intro}>
      <Text accessibilityRole="header" style={styles.title}>
        {title}
      </Text>
      {detail && <Text style={styles.muted}>{detail}</Text>}
    </View>
  );
}

export function Section({ label, children }: { label: string; children: ReactNode }) {
  return (
    <View style={styles.section}>
      <Text accessibilityRole="header" style={styles.sectionTitle}>
        {label}
      </Text>
      <View style={styles.panel}>{children}</View>
    </View>
  );
}

export function ValueRow({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.valueRow}>
      <Text style={[styles.ink, styles.valueLabel]}>{label}</Text>
      <Text style={styles.metric}>{value}</Text>
    </View>
  );
}

export function EmptyState({
  icon,
  title,
  detail,
  children,
}: {
  icon: IconName;
  title: string;
  detail?: string;
  children?: ReactNode;
}) {
  return (
    <View style={styles.empty}>
      <View style={styles.emptyIcon}>
        <Ionicons name={icon} color={colors.accent} size={29} />
      </View>
      <Text accessibilityRole="header" style={styles.emptyTitle}>
        {title}
      </Text>
      {detail && (
        <Text selectable style={[styles.muted, styles.centerText]}>
          {detail}
        </Text>
      )}
      {children}
    </View>
  );
}

export const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  content: { paddingHorizontal: 20, paddingTop: 16, paddingBottom: 28, gap: 18 },
  intro: { gap: 7 },
  title: { color: colors.ink, fontSize: 30, fontWeight: '800', letterSpacing: -0.7 },
  ink: { color: colors.ink, fontSize: 15, fontWeight: '600' },
  muted: { color: colors.muted, fontSize: 14, lineHeight: 21 },
  action: {
    minHeight: 46,
    paddingHorizontal: 13,
    paddingVertical: 8,
    borderRadius: 12,
    justifyContent: 'center',
    alignItems: 'center',
    flexDirection: 'row',
    gap: 7,
    backgroundColor: colors.raised,
    borderWidth: 1,
    borderColor: colors.border,
  },
  actionLabel: {
    fontSize: 14,
    fontWeight: '700',
    color: colors.ink,
    flexShrink: 1,
    textAlign: 'center',
  },
  compact: { minWidth: 46, paddingHorizontal: 9 },
  primary: { backgroundColor: colors.accent, borderColor: colors.accent },
  primaryLabel: { color: colors.accentDark },
  selected: { borderColor: colors.accent },
  dim: { opacity: 0.55 },
  section: { gap: 8 },
  sectionTitle: {
    color: colors.muted,
    fontSize: 13,
    fontWeight: '800',
    letterSpacing: 0.5,
    paddingLeft: 3,
  },
  panel: {
    backgroundColor: colors.surface,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: colors.border,
    padding: 13,
    gap: 11,
  },
  valueRow: {
    minHeight: 30,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
  },
  valueLabel: { flex: 1 },
  metric: {
    color: colors.accent,
    fontSize: 14,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
    flexShrink: 1,
    textAlign: 'right',
  },
  inline: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 8 },
  empty: { padding: 18, alignItems: 'center', gap: 12 },
  emptyIcon: {
    backgroundColor: colors.raised,
    width: 57,
    height: 57,
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
  },
  emptyTitle: { color: colors.ink, fontSize: 21, fontWeight: '800', textAlign: 'center' },
  centerText: { textAlign: 'center' },
});

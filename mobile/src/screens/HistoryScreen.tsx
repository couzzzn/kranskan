import Ionicons from '@expo/vector-icons/Ionicons';
import { FlatList, StyleSheet, Text, View } from 'react-native';
import { useLocale } from '../i18n';
import { useStore } from '../store/app';
import { Action, EmptyState, Intro, Screen, styles } from '../ui/components';
import { colors } from '../ui/theme';

export function HistoryScreen() {
  const { t, language } = useLocale();
  const history = useStore((state) => state.history);
  const clear = useStore((state) => state.clearHistory);
  const clock = new Intl.DateTimeFormat(language, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
  return (
    <Screen>
      <FlatList
        data={history}
        keyExtractor={(item) => `${item.classId}-${item.seenAt}`}
        contentContainerStyle={styles.content}
        ListHeaderComponent={
          <View style={styles.intro}>
            <Intro title={t.historyTitle} detail={t.historyDetail} />
            {history.length > 0 && (
              <Action
                label={t.clearHistory}
                icon="trash-outline"
                onPress={clear}
                style={local.clear}
              />
            )}
          </View>
        }
        ListEmptyComponent={<EmptyState icon="time-outline" title={t.emptyHistory} />}
        renderItem={({ item }) => (
          <View style={local.item}>
            <View style={local.marker}>
              <Ionicons name="scan-outline" size={21} color={colors.accent} />
            </View>
            <View style={local.label}>
              <Text style={styles.ink}>{item.label}</Text>
              <Text style={styles.muted}>{clock.format(item.seenAt)}</Text>
            </View>
            <Text style={styles.metric}>{Math.round(item.score * 100)}%</Text>
          </View>
        )}
      />
    </Screen>
  );
}

const local = StyleSheet.create({
  clear: { alignSelf: 'flex-start', marginTop: 5 },
  item: {
    borderRadius: 13,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
    flexDirection: 'row',
    alignItems: 'center',
    padding: 12,
    gap: 12,
  },
  marker: {
    backgroundColor: colors.accentDark,
    borderRadius: 10,
    width: 38,
    height: 38,
    alignItems: 'center',
    justifyContent: 'center',
  },
  label: { flex: 1 },
});

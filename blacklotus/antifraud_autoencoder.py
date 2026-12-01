"""Обучение автоэнкодера и формирование submission_autoencoder.csv.

Запуск из корня репозитория: python -m blacklotus.antifraud_autoencoder
Зависимости: numpy, pandas, scikit-learn. Меток мошенничества не требуется.
"""
import random

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from .paths import DATA_DIR, OUTPUTS_DIR

SEED = 42
FEATURES = [
    'amount_log', 'balance_log', 'balance_share', 'sender_age',
    'receiver_age', 'receiver_inactive', 'hour_sin', 'hour_cos',
    'amount_missing', 'currency_unknown', 'sender_age_missing',
    'receiver_age_missing', 'receiver_inactive_missing', 'balance_missing',
]


def numeric(series):
    cleaned = (series.str.lower().str.replace('\u00a0', '', regex=False)
               .str.replace(' ', '', regex=False)
               .str.replace(',', '.', regex=False)
               .str.replace(r'[^0-9.\-]', '', regex=True))
    return pd.to_numeric(cleaned, errors='coerce')


def prepare(frame):
    frame = frame.copy()
    frame['decision_time'] = pd.to_datetime(frame['ingestion_time'], utc=True, errors='coerce')
    if frame['decision_time'].isna().any():
        raise ValueError('Некорректное ingestion_time')
    currency = frame['currency'].str.strip().str.upper()
    rates = currency.map({'RUB': 1, 'РУБ': 1, '₽': 1, '643': 1,
                          'USD': 82, 'EUR': 95})
    amount = numeric(frame['amount']).where(lambda x: x > 0) * rates
    balance = numeric(frame['sender_balance_before']).where(lambda x: x > 0) * rates
    sender_age = numeric(frame['sender_account_age_days']).where(lambda x: x >= 0)
    receiver_age = numeric(frame['receiver_account_age_days']).where(lambda x: x >= 0)
    inactive = numeric(frame['receiver_last_activity_days']).where(lambda x: x >= 0)
    local_hour = frame['decision_time'].dt.tz_convert('Europe/Moscow').dt.hour
    frame['amount_log'] = np.log1p(amount)
    frame['balance_log'] = np.log1p(balance)
    frame['balance_share'] = (amount / balance).clip(upper=10)
    frame['sender_age'] = np.log1p(sender_age)
    frame['receiver_age'] = np.log1p(receiver_age)
    frame['receiver_inactive'] = np.log1p(inactive)
    frame['hour_sin'] = np.sin(2 * np.pi * local_hour / 24)
    frame['hour_cos'] = np.cos(2 * np.pi * local_hour / 24)
    frame['amount_missing'] = amount.isna().astype(int)
    frame['currency_unknown'] = rates.isna().astype(int)
    frame['sender_age_missing'] = sender_age.isna().astype(int)
    frame['receiver_age_missing'] = receiver_age.isna().astype(int)
    frame['receiver_inactive_missing'] = inactive.isna().astype(int)
    frame['balance_missing'] = balance.isna().astype(int)
    return frame


def reconstruction_error(model, transformed):
    reconstructed = model.predict(transformed)
    return np.mean((transformed - reconstructed) ** 2, axis=1)


def report_period(name, frame, scores, threshold):
    checked = frame[['record_id', 'transaction_id', 'decision_time']].copy()
    checked['score'] = scores
    checked = checked[checked['score'] >= threshold].copy()
    checked['date_moscow'] = checked['decision_time'].dt.tz_convert('Europe/Moscow').dt.date
    # Грязные и неуникальные transaction_id ограничивают точность дедупликации.
    transaction = checked['transaction_id'].str.strip().str.upper()
    checked['operation_key'] = transaction.where(transaction.ne(''), checked['record_id'])
    daily = checked.groupby('date_moscow')['operation_key'].nunique()
    print(f'\n{name}: отмечено записей {len(checked)} из {len(frame)}')
    print('Уникальных операций по дням (оценка):')
    print(daily.to_string() if len(daily) else 'нет срабатываний')
    print(f'Дней выше лимита 40: {(daily > 40).sum()}')
    print('Эффект при доле фрода среди отобранных:')
    n = int(daily.sum())
    for share in (0.1, 0.2, 0.5):
        effect = n * (share * 40000 - (1 - share) * 10000)
        print(f'  {share:.0%}: {effect:,.0f} руб. до учёта лимита')


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    train = pd.read_csv(DATA_DIR / 'train.csv', dtype=str, keep_default_na=False)
    test = pd.read_csv(DATA_DIR / 'test.csv', dtype=str, keep_default_na=False)
    if not test['record_id'].is_unique:
        raise ValueError('record_id в test.csv должен быть уникальным')
    train = prepare(train).sort_values('decision_time', kind='stable').reset_index(drop=True)
    test = prepare(test)
    first = int(len(train) * 0.6)
    second = int(len(train) * 0.8)
    fit = train.iloc[:first]
    calibration = train.iloc[first:second]
    validation = train.iloc[second:]
    if not (len(fit) and len(calibration) and len(validation)):
        raise ValueError('Недостаточно данных для временного разделения')
    # Границы делаются по моменту времени, чтобы одинаковые моменты не попали в разные части.
    if (fit['decision_time'].max() >= calibration['decision_time'].min() or
            calibration['decision_time'].max() >= validation['decision_time'].min()):
        raise ValueError('Временные границы пересекаются, измените точки разделения')
    if validation['decision_time'].max() > test['decision_time'].min():
        raise ValueError('Периоды train и test пересекаются')

    preprocess = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                               RobustScaler())
    X_fit = np.clip(preprocess.fit_transform(fit[FEATURES]), -10, 10)
    X_cal = np.clip(preprocess.transform(calibration[FEATURES]), -10, 10)
    X_val = np.clip(preprocess.transform(validation[FEATURES]), -10, 10)
    X_test = np.clip(preprocess.transform(test[FEATURES]), -10, 10)
    model = MLPRegressor(hidden_layer_sizes=(10, 4, 10), activation='relu',
                         solver='adam', max_iter=50, batch_size=512,
                         random_state=SEED, early_stopping=False, tol=0.0001)
    model.fit(X_fit, X_fit)
    calibration_error = reconstruction_error(model, X_cal)
    validation_error = reconstruction_error(model, X_val)
    test_error = reconstruction_error(model, X_test)
    threshold = float(np.quantile(calibration_error, 0.99))
    print(f'Нейросеть обучена за {model.n_iter_} эпох; ошибка восстановления: {model.loss_:.6f}')
    print(f'Порог, 99-й процентиль калибровки: {threshold:.6f}')
    for q in (0.95, 0.97, 0.99):
        candidate = float(np.quantile(calibration_error, q))
        report_period(f'Валидация, квантиль {q:.0%}', validation, validation_error, candidate)
    report_period('Тест, выбранный порог', test, test_error, threshold)
    submission = pd.DataFrame({'record_id': test['record_id'],
                               'is_fraud': (test_error >= threshold).astype(int)})
    if len(submission) != len(test) or not submission['record_id'].equals(test['record_id']):
        raise ValueError('Ошибка соответствия строк test.csv')
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUTS_DIR / 'submission_autoencoder.csv'
    submission.to_csv(output, index=False)
    print(f'\nСохранён {output}: {len(submission)} строк')


if __name__ == '__main__':
    main()

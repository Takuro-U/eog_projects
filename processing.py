import numpy
import pandas
from scipy.signal import butter, filtfilt, iirnotch
from sklearn.linear_model import LinearRegression
import os
import datetime

def load_eog_csv(filepath):
    df = pandas.read_csv(filepath, index_col=0)
    ch1 = df["CH1_目尻電位"].values
    ch2 = df["CH2_目の上電位"].values
    return ch1, ch2

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def notch_filter(data, notch_freq, fs, quality=30):
    nyq = 0.5 * fs
    freq = notch_freq / nyq
    b, a = iirnotch(freq, quality)
    y = filtfilt(b, a, data)
    return y

def calc_mean_and_diff_mean(signal):
    diff_signal = numpy.diff(signal, prepend=signal[0])
    mean_val = numpy.mean(signal)
    diff_mean = numpy.mean(diff_signal)
    return mean_val, diff_mean

def calc_max_diff(signal):
    diff_signal = numpy.diff(signal, prepend=signal[0])
    return numpy.max(numpy.abs(diff_signal))

def preprocess_eog_by_window(ch1, ch2, fs=200, window_sec=1):
    window_size = fs * window_sec
    num_windows = len(ch1) // window_size

    all_features = []

    for i in range(num_windows):
        start = i * window_size
        end = start + window_size

        ch1_win = ch1[start:end]
        ch2_win = ch2[start:end]

        ch1_f = notch_filter(butter_bandpass_filter(ch1_win, 0.05, 30, fs), 50, fs)
        ch2_f = notch_filter(butter_bandpass_filter(ch2_win, 0.05, 30, fs), 50, fs)

        ch1_mean, ch1_diff_mean = calc_mean_and_diff_mean(ch1_f)
        ch2_mean, ch2_diff_mean = calc_mean_and_diff_mean(ch2_f)
        ch2_max_diff = calc_max_diff(ch2_f)

        time_sec = i * window_sec

        features = [
            time_sec,
            ch1_mean, ch1_diff_mean,
            ch2_mean, ch2_diff_mean,
            ch2_max_diff
        ]
        all_features.append(features)

    return all_features

def save_features_csv(all_features, output_dir="./processed_data"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"processed_features_windows_{timestamp}.csv"

    df_feat = pandas.DataFrame(all_features, columns=[
        "Time_sec",
        "CH1_mean", "CH1_diff_mean",
        "CH2_mean", "CH2_diff_mean",
        "CH2_diff_max"
    ])

    filepath = os.path.join(output_dir, filename)
    df_feat.to_csv(filepath, index=False)
    print(f"ウィンドウごとの特徴量をCSVに保存しました: {filepath}")
    return filepath

if __name__ == "__main__":
    file_name = "dummy_eog_20250722_040320.csv"
    input_filepath = f"./dummy_data/{file_name}"

    ch1, ch2 = load_eog_csv(input_filepath)
    features_by_window = preprocess_eog_by_window(ch1, ch2, fs=200, window_sec=1)
    save_features_csv(features_by_window)

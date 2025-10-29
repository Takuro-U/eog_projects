import numpy
import pandas
import datetime
import os

def generate_smooth_wave_irregular(duration_samples):
    t = numpy.linspace(0, 1, duration_samples)
    
    rise_power = numpy.random.uniform(1.5, 3.0)
    fall_power = numpy.random.uniform(2.0, 4.0)

    half = duration_samples // 2
    rise = t[:half] ** rise_power
    fall = (1 - t[half:]) ** fall_power
    wave = numpy.concatenate([rise, fall])

    wave += numpy.random.randn(duration_samples) * 0.01

    wave = wave - numpy.mean(wave)
    wave = wave / numpy.max(numpy.abs(wave))

    return wave

def generate_eog_event(channels, direction, amplitude, duration_samples, influence=0.3):
    wave = generate_smooth_wave_irregular(duration_samples)

    event = {ch: numpy.zeros(duration_samples) for ch in channels}

    if direction == "up":
        event["CH2"] += amplitude * wave
        event["CH1"] += amplitude * influence * wave
    elif direction == "down":
        event["CH2"] -= amplitude * wave
        event["CH1"] -= amplitude * influence * wave
    elif direction == "right":
        event["CH1"] += amplitude * wave
        event["CH2"] -= amplitude * influence * wave
    elif direction == "left":
        event["CH1"] -= amplitude * wave
        event["CH2"] += amplitude * influence * wave

    return event

def generate_eog_dummy_data(duration_sec=10, sampling_rate=200, num_events=5):
    n_samples = duration_sec * sampling_rate
    t = numpy.linspace(0, duration_sec, n_samples)

    base_walk = numpy.cumsum(numpy.random.randn(n_samples) * 0.002)
    ch1 = base_walk + numpy.random.randn(n_samples) * 0.01
    ch2 = base_walk + numpy.random.randn(n_samples) * 0.01

    for _ in range(num_events):
        direction = numpy.random.choice(["up", "down", "left", "right"])
        amplitude = numpy.random.uniform(0.2, 0.6)

        duration_ms = numpy.random.randint(200, 800)
        duration = int(duration_ms * sampling_rate / 1000)

        start_idx = numpy.random.randint(0, n_samples - duration)

        event = generate_eog_event(["CH1", "CH2"], direction, amplitude, duration)

        ch1[start_idx:start_idx + duration] += event["CH1"]
        ch2[start_idx:start_idx + duration] += event["CH2"]

    data_frame = pandas.DataFrame({
        "CH1_目尻電位": ch1,
        "CH2_目の上電位": ch2,
    }, index=t)
    data_frame.index.name = "Time_sec"

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = "./dummy_data"
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"dummy_eog_{timestamp}.csv")
    data_frame.to_csv(filename)

    print(f"ダミーEOG波形をCSV出力しました: {filename}")
    return data_frame

if __name__ == "__main__":
    generate_eog_dummy_data()

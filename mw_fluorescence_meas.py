import nidaqmx
from nidaqmx.constants import WAIT_INFINITELY, TerminalConfiguration
import time
import datetime
import pyvisa
import puzzlepiece as pzp
from pyqtgraph.Qt import QtWidgets
import pyqtgraph as pg
import numpy as np
import time
import matplotlib.pyplot as plt


def save_csv(x, y, name):
    data = np.vstack((x, y)).T
    np.savetxt(name, data)

def save_csv2(name, *rows):
    data = np.vstack(rows).T
    np.savetxt(name, data)


class FunctionGenerator(pzp.Piece):
    def define_params(self):
        self.rm = pyvisa.ResourceManager()
        self.inst = None

        @pzp.param.dropdown(self, "Serial", "")
        def get_serials():
            if self.puzzle.debug:
                return None
            return [serial for serial in self.rm.list_resources() if "SSG" in serial]

        @pzp.param.connect(self)
        def connect():
            if self.puzzle.debug:
                return 1
            self.inst = self.rm.open_resource(self["Serial"].get_value())
            return 1

        @pzp.param.disconnect(self)
        def disconnect():
            if self.puzzle.debug or self.inst is None:
                return 1
            self.inst.close()
            self.inst = None
            return 1

        @pzp.param.spinbox(self, "Frequency (MHz)", 2873.0, 0.001, 5000.0)
        @self._ensure_connected
        def set_freq(value):
            self.inst.write(f":FREQ {value/1000.0} GHz")

        @pzp.param.spinbox(self, "Level (dBm)", 20.0, -60.0, 20.0)
        @self._ensure_connected
        def set_level(value):
            self.inst.write(f":POW {value} dBm")

        @pzp.param.checkbox(self, "Amplitude Modulation (Ext)", 0)
        @self._ensure_connected
        def set_AmpMod(value):
            self.inst.write(f":AM:SOUR EXT")  
            self.inst.write(f":AM:STAT {'ON' if value else 'OFF'}")

        @pzp.param.spinbox(self, "AM Depth (%)", 50, 0.1, 100)
        @self._ensure_connected
        def set_am_level(value):
            self.inst.write(f":AM:DEPT {value/100}")

        @pzp.param.checkbox(self, "Frequency Modulation (Ext)", 0)
        @self._ensure_connected
        def set_AmpMod(value):
            self.inst.write(f":FM:SOUR EXT")  
            self.inst.write(f":FM:STAT {'ON' if value else 'OFF'}")

        @pzp.param.spinbox(self, "FM Deviation (kHZ)", 1000, 0, 100000)
        @self._ensure_connected
        def set_am_level(value):
            self.inst.write(f":FM1:DEV {value} kHZ")
            final_value = float(self.inst.query(":FM1:DEV?").removesuffix('\n'))  # In HZ
            return final_value / 1000

        @pzp.param.checkbox(self, "MOD ON", 0)
        @self._ensure_connected
        def set_MOD(value):
            self.inst.write(f":MOD {'ON' if value else 'OFF'}")

        @pzp.param.checkbox(self, "RF ON", 0)
        @self._ensure_connected
        def set_RF(value):
            self.inst.write(f":OUTP {'ON' if value else 'OFF'}")

    @pzp.piece.ensurer
    def _ensure_connected(self):
        if not self.puzzle.debug and not self['connected'].value:
            raise Exception("Generator not connected")


class ReferenceGenerator(pzp.Piece):
    def define_params(self):
        self.rm = pyvisa.ResourceManager()
        self.inst = None

        @pzp.param.dropdown(self, "Serial", "")
        def get_serials():
            if self.puzzle.debug:
                return None
            return [serial for serial in self.rm.list_resources() if "SSG" in serial]

        @pzp.param.connect(self)
        def connect():
            if self.puzzle.debug:
                return 1
            self.inst = self.rm.open_resource(self["Serial"].get_value())
            return 1

        @pzp.param.disconnect(self)
        def disconnect():
            if self.puzzle.debug or self.inst is None:
                return 1
            self.inst.close()
            self.inst = None
            return 1


def get_daq_ai_channels():
    channel_names = []
    for device in nidaqmx.system.System.local().devices:
        for channel in device.ai_physical_chans:
            channel_names.append(channel.name)

    return channel_names

# FM_5kHz_POW_1.6mW_avg_3000_rate_100Hz_MW_10dBm_dev_280kHz_gain_60_brk_30000ms_tc_3s_slope_24db_sensitivity_50uV_concentrated

class NIdaqDualAIReader(pzp.Piece):
    def define_params(self):
        pzp.param.spinbox(self, "Sample nb", 100, 1, 100000)(None)
        pzp.param.spinbox(self, "Sample rate (Hz)", 1000, 1, 999999)(None)

        @pzp.param.dropdown(self, "Channel 1", "")
        def get_serials():
            if self.puzzle.debug:
                return None
            return get_daq_ai_channels()
        
        @pzp.param.dropdown(self, "Channel 2", "")
        def get_serials():
            if self.puzzle.debug:
                return None
            return get_daq_ai_channels()

        @pzp.param.dropdown(self, "Channel 3", "")
        def get_serials():
            if self.puzzle.debug:
                return None
            return get_daq_ai_channels()

        @pzp.param.connect(self)
        def connect():
            if self.puzzle.debug:
                return 1
            self.task = nidaqmx.Task()
            for i in range(3):
                channel = self[f"Channel {i+1}"].value
                if channel != "":
                    self.task.ai_channels.add_ai_voltage_chan(channel, terminal_config=TerminalConfiguration.DIFF, min_val=-10, max_val=10)
            self.actions["Apply settings"]()
            return 1

        @pzp.param.disconnect(self)
        def disconnect():
            if self.puzzle.debug or self.task is None:
                return 0
            self.task.close()
            return 0

        @pzp.param.array(self, 'values')
        @self._ensure_connected
        def values():
            if self.puzzle.debug:
                return np.random.random((2, 100))
            return self.task.read(nidaqmx.constants.READ_ALL_AVAILABLE, timeout=WAIT_INFINITELY)

    def define_actions(self):
        @pzp.action.define(self, "Apply settings")
        def apply():
            rate = self["Sample rate (Hz)"].value
            samps = self["Sample nb"].value
            self.task.timing.cfg_samp_clk_timing(rate, samps_per_chan=samps)        

    @pzp.piece.ensurer
    def _ensure_connected(self):
        if not self.puzzle.debug and not self['connected'].value:
            raise Exception("AI card not connected")


class MeasurementLockInFM(pzp.Piece):
    def define_params(self):
        pzp.param.spinbox(self, "Frequency start (MHz)", 2850, 0.01, 100000, v_step=1)(None)
        pzp.param.spinbox(self, "Frequency end (MHz)", 2890, 0.01, 100000, v_step=1)(None)
        pzp.param.spinbox(self, "Steps", 10, 2, 999999)(None)
        pzp.param.spinbox(self, "Break time (ms)", 500, 1, 999999)(None)
        pzp.param.text(self, "Measurement name", "measurement_FM")(None)
        pzp.param.progress(self, "progress")(None)


    def define_actions(self):
        @pzp.action.define(self, "Start measurement")
        def measure():
            steps = self["Steps"].value
            frequencies = np.linspace(self["Frequency start (MHz)"].value, self["Frequency end (MHz)"].value, steps)
            capture_card = self.puzzle["Lockin"]
            generator = self.puzzle["Generator"]
            generator["RF ON"].set_value(1)

            mean_X = np.zeros_like(frequencies)
            mean_Y = np.zeros_like(frequencies)
            mean_R = np.zeros_like(frequencies)
            mean_raw_signal = np.zeros_like(frequencies)
            idx = 0

            n = frequencies.size
            for i in self["progress"].iter(range(len(frequencies))):
                generator["Frequency (MHz)"].set_value(frequencies[i])

                # Wait some time to fully reflect changes
                time1 = time.perf_counter()
                while (time.perf_counter()-time1)*1000 < self["Break time (ms)"].value:
                    self.puzzle.process_events()

                # Measure the input voltages
                values = capture_card["values"].get_value()
                mean_X[i] = np.mean(values[0, :])
                mean_Y[i] = np.mean(values[1, :])
                mean_R[i] = np.mean(np.sqrt(np.sum(values[:2, :]**2, axis=0)))
                mean_raw_signal[i] = np.mean(values[2, :])

                idx += 1

            # date_str = str(datetime.datetime.now()).replace(":", "_")
            # name = f"{date_str}_{self["Measurement name"].value}"
            stime = time.strftime('%Y%m%d-%H%M-%S')
            name = stime + "_" + f"{self["Measurement name"].value}"
            save_csv2(f"{name}.csv", frequencies, mean_X, mean_Y, mean_R, mean_raw_signal)
            # self["Measurement name"].set_value(name)

            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 6))
            ax1.plot(frequencies, mean_X, 'r.-', markersize=6, label='X')
            #ax1.plot(frequencies, mean_Y, 'b.-', markersize=6, label='Y')
            #ax1.plot(frequencies, mean_R, 'k.--', markersize=6, label='R')                       
            ax1.set_xlabel("Frequency [GHz]")
            ax1.set_ylabel("Signal [V]")
            ax1.grid()
            ax1.legend()

            ax2.plot(frequencies, mean_Y, 'b.-', markersize=6, label='Y')
            #ax2.plot(frequencies, mean_raw_signal, 'b.-', markersize=6)
            #ax2.set_title("Averaged raw signal from PD")
            ax2.set_xlabel("Frequency [GHz]")
            ax2.set_ylabel("Signal [V]")
            ax2.grid()

            ax3.plot(frequencies, mean_raw_signal, 'b.-', markersize=6)
            ax3.set_title("Averaged raw signal from PD")
            ax3.set_xlabel("Frequency [GHz]")
            ax3.set_ylabel("Signal [V]")
            ax3.grid()

            plt.show()


class RepeatMeasurement(pzp.Piece):
    def define_params(self):
        pzp.param.spinbox(self, "Repeat nb", 2, 1)(None)
        pzp.param.progress(self, "progress")(None)

    def define_actions(self):
        @pzp.action.define(self, "Start measurement")
        def measure():
            N = self["Repeat nb"].value
            measurement_piece = self.puzzle["Measurement"]
            name_param = measurement_piece["Measurement name"]
            default_name = name_param.value

            data = []
            freq = None
            for i in self["progress"].iter(range(1, N + 1)):
                name = f"{default_name}_rep_{i}"
                name_param.set_value(name)
                measurement_piece.actions["Start measurement"]()
                raw = np.loadtxt(f"{name}.csv", delimiter=' ')
                freq = raw[:, 0]
                data.append(raw[:, 1:].T)

            data = np.array(data)
            mean = np.mean(data, axis=0)
            plt.figure()
            plt.plot(freq, mean[0], 'b.-', label='X')
            plt.plot(freq, mean[1], 'r.-', label="Y")
            plt.xlabel("Frequency [GHz]")
            plt.ylabel("Lockin signal [A.U.]")
            plt.legend()
            plt.grid()

            plt.figure()
            plt.plot(freq, mean[3], 'k-.')
            plt.xlabel("Frequency [GHz]")
            plt.ylabel("PD signal [V]")
            plt.grid()
            plt.show()
            



                
                


app = pzp.QApp([])
puzzle = pzp.Puzzle(debug=False)

puzzle.add_piece("Generator", FunctionGenerator, 0, 0)
# puzzle.add_piece("Photon counter", NIdaqAIReader, 0, 1)
puzzle.add_piece("Lockin", NIdaqDualAIReader, 0, 1)
puzzle.add_piece("Measurement", MeasurementLockInFM,1, 0)
puzzle.add_piece("Repeated measurement", RepeatMeasurement, 1, 1)

puzzle.show()
app.exec()

# rm = pyvisa.ResourceManager()
# rm.list_resources()
# inst = rm.open_resource('USB0::0xF4EC::0x1502::SSG5XA7CA00096::INSTR')
# print(inst.query("*IDN?"))
# print(inst.write(":FREQ 3.1 GHz"))



"""
                        plt.figure()
                            plt.plot(raw_v, 'r.-')
                            plt.xlabel("Sample n")
                            plt.ylabel("Raw voltage")
                            plt.title("Raw measurement")



with nidaqmx.Task() as task:
    task.ai_channels.add_ai_voltage_chan("Dev1/ai0", min_val=-10, max_val=10)
    while True:
        print(task.read())  
        time.sleep(0.5)

"""

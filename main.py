#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AI-агент реального обзвона с использованием SIP (PJSIP), Mistral LLM,
синтеза речи (gTTS) и распознавания речи (Google Speech Recognition).
Графический интерфейс на PyQt5.
"""

import sys
import os
import json
import re
import threading
import queue
import tempfile
import wave
import time
from datetime import datetime

from PyQt5.QtCore import QThread, pyqtSignal, QTimer, Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTableWidget, QTableWidgetItem,
    QHeaderView, QDialog, QTextEdit, QLineEdit, QDialogButtonBox,
    QFormLayout, QMessageBox, QGroupBox, QComboBox
)

# Попытка импорта PJSIP
try:
    import pjsua2 as pj
except ImportError:
    pj = None

# Mistral
try:
    from mistralai import Mistral
except ImportError:
    Mistral = None

# TTS
try:
    from gtts import gTTS
except ImportError:
    gTTS = None

# ASR
try:
    import speech_recognition as sr
except ImportError:
    sr = None

# ====================== Глобальные настройки ======================
class Settings:
    def __init__(self):
        self.mistral_key = ""
        self.mistral_model = "mistral-large-latest"
        self.product = "китайский фарфор"
        self.website = "https://example.com"
        self.max_user_messages = 3
        self.ring_timeout = 30  # секунд
        # SIP
        self.sip_server = ""
        self.sip_user = ""
        self.sip_password = ""

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    def from_dict(self, d):
        for k, v in d.items():
            if hasattr(self, k):
                setattr(self, k, v)

# ====================== Менеджер SIP-звонков ======================
class SIPCallManager(QThread):
    """Поток для инициализации SIP и совершения звонков."""
    status_changed = pyqtSignal(str, str, str)   # phone, status, interest
    log_signal = pyqtSignal(str)
    call_finished = pyqtSignal(str)              # phone

    def __init__(self, numbers, statuses, settings, parent=None):
        super().__init__(parent)
        self.numbers = numbers
        self.statuses = statuses
        self.settings = settings
        self.stop_flag = False
        self.current_phone = None
        self.account = None
        self.current_call = None
        self.media_player = None
        self.audio_recorder = None
        self.answer_event = threading.Event()
        self.call_result_queue = queue.Queue()

    def run(self):
        if pj is None:
            self.log_signal.emit("Ошибка: библиотека pjsua2 не установлена.")
            return
        # Инициализация PJSIP
        try:
            ep_cfg = pj.EpConfig()
            ep_cfg.uaConfig.maxCalls = 1
            ep = pj.Endpoint.instance()
            ep.libCreate()
            ep.libInit(ep_cfg)
            # Транспорт UDP
            tcfg = pj.TransportConfig()
            ep.transportCreate(pj.PJSIP_TRANSPORT_UDP, tcfg)
            ep.libStart()
            # Создание SIP-аккаунта
            acc_cfg = pj.AccountConfig()
            acc_cfg.idUri = f"sip:{self.settings.sip_user}@{self.settings.sip_server}"
            acc_cfg.regConfig.registrarUri = f"sip:{self.settings.sip_server}"
            cred = pj.AuthCredInfo("digest", "*", self.settings.sip_user, 0, self.settings.sip_password)
            acc_cfg.sipConfig.authCreds.append(cred)
            self.account = ep.accountCreate(acc_cfg)
        except Exception as e:
            self.log_signal.emit(f"Ошибка инициализации SIP: {e}")
            return

        # Обзвон
        for phone in self.numbers:
            if self.stop_flag:
                break
            # Проверка статуса (не звонить на неактивные)
            status_info = self.statuses.get(phone, {"status": "active"})
            if status_info.get("status") == "inactive":
                self.log_signal.emit(f"{phone} неактивен, пропускаю.")
                continue

            self.current_phone = phone
            self.log_signal.emit(f"Звоню на {phone}")
            call = None
            try:
                # Совершение вызова
                call = self.account.makeCall(f"sip:{phone}@{self.settings.sip_server}")
                # Ожидание ответа или тайм-аут
                start_time = time.time()
                while call.getInfo().state != pj.PJSIP_INV_STATE_CONFIRMED:
                    time.sleep(0.1)
                    if time.time() - start_time > self.settings.ring_timeout:
                        call.hangup(pj.PJSIP_SC_REQUEST_TIMEOUT)
                        self.log_signal.emit(f"{phone} не ответил (тайм-аут).")
                        self.status_changed.emit(phone, "не активный", "")
                        self.statuses[phone] = {"status": "inactive", "last_call": datetime.now().isoformat()}
                        break
                else:
                    # Абонент ответил
                    self.log_signal.emit(f"{phone} ответил.")
                    self.process_answered_call(call, phone)
            except Exception as e:
                self.log_signal.emit(f"Ошибка вызова {phone}: {e}")
                self.status_changed.emit(phone, "не активный", "")
                self.statuses[phone] = {"status": "inactive", "last_call": datetime.now().isoformat()}
            finally:
                if call and call.getInfo().state != pj.PJSIP_INV_STATE_DISCONNECTED:
                    try:
                        call.hangup(pj.PJSIP_SC_OK)
                    except:
                        pass
                self.call_finished.emit(phone)
                time.sleep(1)  # пауза между звонками

        # Завершение
        ep.libDestroy()
        self.log_signal.emit("Обзвон завершён.")

    def process_answered_call(self, call, phone):
        """Диалог с абонентом после ответа."""
        # Создаём генератор сообщений
        dialogue_state = {"history": [], "user_msg_count": 0}
        # Первое сообщение от агента
        try:
            first_msg = self.get_agent_message("start", dialogue_state)
        except Exception as e:
            self.log_signal.emit(f"Ошибка LLM: {e}")
            self.play_text_and_wait(call, "Извините, произошла ошибка. До свидания.")
            self.status_changed.emit(phone, "отсутствие интереса", "no_interest")
            return

        self.play_text_and_wait(call, first_msg)
        if dialogue_state.get("last_intent") == "interest":
            self.status_changed.emit(phone, "заинтересован", "interest")
            self.statuses[phone] = {"status": "interest", "last_call": datetime.now().isoformat()}
            return
        if dialogue_state.get("last_intent") == "no_interest":
            self.status_changed.emit(phone, "отсутствие интереса", "no_interest")
            self.statuses[phone] = {"status": "no_interest", "last_call": datetime.now().isoformat()}
            return

        # Цикл вопрос-ответ
        while dialogue_state["user_msg_count"] < self.settings.max_user_messages:
            self.log_signal.emit("Слушаю ответ абонента...")
            user_text = self.listen_and_recognize(call)
            if not user_text:
                self.play_text_and_wait(call, "Извините, я не расслышала. До свидания.")
                self.status_changed.emit(phone, "отсутствие интереса", "no_interest")
                break
            self.log_signal.emit(f"Абонент: {user_text}")
            dialogue_state["history"].append({"role": "user", "content": user_text})
            dialogue_state["user_msg_count"] += 1

            try:
                agent_msg = self.get_agent_message("continue", dialogue_state)
            except Exception as e:
                self.log_signal.emit(f"Ошибка LLM: {e}")
                agent_msg = "Извините, произошла ошибка."

            self.play_text_and_wait(call, agent_msg)
            intent = dialogue_state.get("last_intent")
            if intent == "interest":
                self.status_changed.emit(phone, "заинтересован", "interest")
                break
            elif intent == "no_interest":
                self.status_changed.emit(phone, "отсутствие интереса", "no_interest")
                break
        else:
            # Превышен лимит сообщений
            self.play_text_and_wait(call, "Извините за беспокойство. До свидания.")
            self.status_changed.emit(phone, "отсутствие интереса", "no_interest")

    def get_agent_message(self, state, dialogue_state):
        """Запрос к Mistral, возвращает текст сообщения и сохраняет намерение."""
        if Mistral is None:
            raise RuntimeError("Mistral API не установлен")
        client = Mistral(api_key=self.settings.mistral_key)
        system_prompt = (
            f"Ты — дружелюбный женский голосовой помощник. "
            f"Предлагаешь {self.settings.product}. Отвечай на русском приятным тоном. "
            "Выводи только текст реплики. В конце реплики после разделителя '###' укажи одно слово: "
            "interest, no_interest или continue."
        )
        messages = [{"role": "system", "content": system_prompt}]
        if state == "start":
            messages.append({"role": "user", "content": "Представься и предложи товар."})
        else:
            messages.extend(dialogue_state["history"][-5:])  # последние сообщения
        response = client.chat.complete(
            model=self.settings.mistral_model,
            messages=messages,
            temperature=0.3
        )
        full_text = response.choices[0].message.content.strip()
        if "###" in full_text:
            parts = full_text.rsplit("###", 1)
            text = parts[0].strip()
            intent = parts[1].strip().lower()
        else:
            text = full_text
            intent = "continue"  # fallback
        dialogue_state["last_intent"] = intent
        dialogue_state["history"].append({"role": "assistant", "content": text})
        return text

    def play_text_and_wait(self, call, text):
        """Синтезирует речь и проигрывает в вызове."""
        if gTTS is None:
            self.log_signal.emit("TTS не установлен, проигрываю тишину.")
            return
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tts = gTTS(text=text, lang="ru")
            tts.save(tmp.name)
            wav_path = tmp.name.replace(".mp3", ".wav")
            # Конвертация mp3->wav (для pjsua2) – здесь упрощённо, реально надо ffmpeg
            # Для примера используем pydub
            try:
                from pydub import AudioSegment
                sound = AudioSegment.from_mp3(tmp.name)
                sound.export(wav_path, format="wav")
            except ImportError:
                self.log_signal.emit("pydub не установлен, конвертация пропущена.")
                return
        # Проигрываем wav в вызове
        try:
            player = call.getMedia().getAudioMedia()
            player.playFile(wav_path)
            # Ждём, пока файл проигрывается (время можно рассчитать)
            with wave.open(wav_path, 'rb') as wf:
                duration = wf.getnframes() / wf.getframerate()
            time.sleep(duration + 0.5)
        except Exception as e:
            self.log_signal.emit(f"Ошибка проигрывания: {e}")
        finally:
            os.unlink(tmp.name)
            if os.path.exists(wav_path):
                os.unlink(wav_path)

    def listen_and_recognize(self, call, timeout=5):
        """Захват аудио с микрофона и распознавание речи."""
        if sr is None:
            return None
        r = sr.Recognizer()
        with sr.Microphone() as source:
            # Небольшая калибровка
            r.adjust_for_ambient_noise(source, duration=1)
            self.log_signal.emit("Говорите...")
            try:
                audio = r.listen(source, timeout=timeout)
            except sr.WaitTimeoutError:
                return None
        try:
            text = r.recognize_google(audio, language="ru-RU")
            return text
        except sr.UnknownValueError:
            return None
        except sr.RequestError:
            return None

    def stop(self):
        self.stop_flag = True

# ====================== Графический интерфейс ======================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = Settings()
        self.load_settings()
        self.numbers = []
        self.statuses = {}
        self.load_statuses()
        self.sip_manager = None
        self.init_ui()
        self.setWindowTitle("AI-агент реального обзвона (SIP + Mistral)")
        self.resize(800, 600)

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Кнопки
        btn_layout = QHBoxLayout()
        self.btn_load = QPushButton("📂 Загрузить номера")
        self.btn_load.clicked.connect(self.load_numbers)
        self.btn_start = QPushButton("▶ Начать обзвон")
        self.btn_start.clicked.connect(self.start_calling)
        self.btn_start.setEnabled(False)
        self.btn_stop = QPushButton("⏹ Остановить")
        self.btn_stop.clicked.connect(self.stop_calling)
        self.btn_stop.setEnabled(False)
        self.btn_settings = QPushButton("⚙ Настройки")
        self.btn_settings.clicked.connect(self.open_settings)
        btn_layout.addWidget(self.btn_load)
        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addWidget(self.btn_settings)
        layout.addLayout(btn_layout)

        # Таблица номеров
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Номер телефона", "Статус"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)

        # Лог
        log_group = QGroupBox("Лог")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

    # ---- Загрузка / сохранение ----
    def load_numbers(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выберите TXT файл с номерами", "", "Text files (*.txt)"
        )
        if not file_path:
            return
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось прочитать файл: {e}")
            return
        pattern = re.compile(r"^\+7\(\d{3}\)\d{3}-\d{2}-\d{2}$")
        self.numbers = []
        for line in lines:
            num = line.strip()
            if pattern.match(num):
                self.numbers.append(num)
        if not self.numbers:
            QMessageBox.warning(self, "Внимание", "Не найдено номеров в формате +7(900)111-111-11")
            return
        self.populate_table()
        self.btn_start.setEnabled(True)
        self.log(f"Загружено {len(self.numbers)} номеров")

    def populate_table(self):
        self.table.setRowCount(0)
        for phone in self.numbers:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(phone))
            status_info = self.statuses.get(phone, {"status": "active"})
            display = {"active": "активный", "inactive": "не активный",
                       "interest": "заинтересован", "no_interest": "отсутствие интереса"}
            item = QTableWidgetItem(display.get(status_info["status"], status_info["status"]))
            self.table.setItem(row, 1, item)

    def load_statuses(self):
        try:
            with open("call_statuses.json", "r", encoding="utf-8") as f:
                self.statuses = json.load(f)
        except:
            self.statuses = {}

    def save_statuses(self):
        with open("call_statuses.json", "w", encoding="utf-8") as f:
            json.dump(self.statuses, f, ensure_ascii=False, indent=2)

    def load_settings(self):
        try:
            with open("settings.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                self.settings.from_dict(data)
        except:
            pass

    def save_settings(self):
        with open("settings.json", "w", encoding="utf-8") as f:
            json.dump(self.settings.to_dict(), f, ensure_ascii=False, indent=2)

    # ---- Управление звонками ----
    def start_calling(self):
        if not self.settings.sip_server or not self.settings.sip_user:
            QMessageBox.warning(self, "SIP", "Настройте SIP-аккаунт в меню настроек.")
            return
        if Mistral is None:
            QMessageBox.warning(self, "Mistral", "Установите библиотеку mistralai и введите API-ключ.")
            return
        if gTTS is None or sr is None:
            QMessageBox.warning(self, "Зависимости", "Установите gTTS и SpeechRecognition (pip install gTTS SpeechRecognition)")
            return
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_load.setEnabled(False)

        self.sip_manager = SIPCallManager(self.numbers, self.statuses, self.settings)
        self.sip_manager.log_signal.connect(self.log)
        self.sip_manager.status_changed.connect(self.on_status_update)
        self.sip_manager.call_finished.connect(self.on_call_finished)
        self.sip_manager.start()

    def stop_calling(self):
        if self.sip_manager:
            self.sip_manager.stop()
            self.btn_stop.setEnabled(False)

    def on_status_update(self, phone, status_display, interest):
        # Обновляем таблицу и файл статусов
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).text() == phone:
                self.table.item(row, 1).setText(status_display)
                break
        self.save_statuses()

    def on_call_finished(self, phone):
        self.log(f"Звонок на {phone} завершён.")
        if self.sip_manager and not self.sip_manager.isRunning():
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.btn_load.setEnabled(True)

    def open_settings(self):
        dialog = SettingsDialog(self.settings)
        if dialog.exec_() == QDialog.Accepted:
            self.save_settings()
            self.log("Настройки сохранены.")

    def log(self, message):
        self.log_text.append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

# ====================== Диалог настроек ======================
class SettingsDialog(QDialog):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.setWindowTitle("Настройки")
        layout = QFormLayout()
        self.mistral_key = QLineEdit(settings.mistral_key)
        self.mistral_key.setEchoMode(QLineEdit.Password)
        layout.addRow("Mistral API-ключ:", self.mistral_key)
        self.mistral_model = QLineEdit(settings.mistral_model)
        layout.addRow("Модель:", self.mistral_model)
        self.product = QLineEdit(settings.product)
        layout.addRow("Товар:", self.product)
        self.website = QLineEdit(settings.website)
        layout.addRow("Сайт:", self.website)
        self.max_msg = QLineEdit(str(settings.max_user_messages))
        layout.addRow("Макс. сообщений:", self.max_msg)
        self.ring_timeout = QLineEdit(str(settings.ring_timeout))
        layout.addRow("Таймаут звонка (сек):", self.ring_timeout)
        # SIP
        self.sip_server = QLineEdit(settings.sip_server)
        layout.addRow("SIP-сервер:", self.sip_server)
        self.sip_user = QLineEdit(settings.sip_user)
        layout.addRow("SIP-пользователь:", self.sip_user)
        self.sip_password = QLineEdit(settings.sip_password)
        self.sip_password.setEchoMode(QLineEdit.Password)
        layout.addRow("SIP-пароль:", self.sip_password)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.setLayout(layout)

    def save(self):
        self.settings.mistral_key = self.mistral_key.text().strip()
        self.settings.mistral_model = self.mistral_model.text().strip()
        self.settings.product = self.product.text().strip()
        self.settings.website = self.website.text().strip()
        self.settings.max_user_messages = int(self.max_msg.text() or "3")
        self.settings.ring_timeout = int(self.ring_timeout.text() or "30")
        self.settings.sip_server = self.sip_server.text().strip()
        self.settings.sip_user = self.sip_user.text().strip()
        self.settings.sip_password = self.sip_password.text()
        self.accept()

# ====================== Запуск ======================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    if pj is None:
        QMessageBox.warning(None, "pjsua2", "Библиотека pjsua2 не найдена. Звонки будут невозможны.")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

import tkinter as tk
from tkinter import filedialog as fd
from tkinter import messagebox as mb

import customtkinter as ctk

try:
    from backend import PrescriptionBackend
except Exception:
    PrescriptionBackend = None  # type: ignore

try:
    import numpy as np  # placeholder for data handling
except Exception:  # pragma: no cover
    np = None
try:
    import pandas as pd  # placeholder for data handling
except Exception:  # pragma: no cover
    pd = None


# ---------------------------- Styling Helpers ---------------------------- #
def center_window(window: tk.Tk, width: int, height: int) -> None:
    window.update_idletasks()
    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()
    x = int((screen_width / 2) - (width / 2))
    y = int((screen_height / 2) - (height / 2))
    window.geometry(f"{width}x{height}+{x}+{y}")


def create_styles() -> None:
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("green")


# ---------------------------- Rounded Card (Canvas) ---------------------------- #
def rounded_rect(canvas: tk.Canvas, x1: int, y1: int, x2: int, y2: int, r: int, **kwargs) -> int:
    points = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
        x1 + r, y1,
    ]
    return canvas.create_polygon(points, **kwargs, smooth=True)


# ---------------------------- UI Construction ---------------------------- #
class PrescriptionAnalyzerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MedScanner")
        self.root.minsize(1000, 700)
        center_window(self.root, 1000, 700)

        self.selected_role = tk.StringVar(value="Patient")
        self.selected_language = tk.StringVar(value="English")
        self.selected_file_path = tk.StringVar(value="No file selected")

        # Backend controller
        self.backend = PrescriptionBackend() if PrescriptionBackend else None

        # Store UI elements for translation
        self.ui_elements = {}
        self.current_view = None  # Store current extracted data view

        create_styles()
        self._build_layout_ctk()
        
        # Listen to language changes
        self.selected_language.trace("w", self._on_language_change)

    def _build_layout_ctk(self) -> None:
        container = ctk.CTkFrame(self.root, corner_radius=12)
        container.pack(fill="both", expand=True, padx=24, pady=24)
        container.grid_columnconfigure(0, weight=1)
        for r in (0, 1, 2, 3, 4, 5):
            container.grid_rowconfigure(r, weight=0)
        container.grid_rowconfigure(2, weight=1)

        self.create_header(container)
        self.create_role_and_upload(container)
        self.create_info_section(container)
        self.create_accessibility_bar(container)
        self.create_footer(container)

    # ---------------------------- Header ---------------------------- #
    def create_header(self, parent: ctk.CTkFrame) -> None:
        header = ctk.CTkFrame(parent, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        title = ctk.CTkLabel(header, text="Prescription Analyzer", font=ctk.CTkFont(family="Segoe UI", size=26, weight="bold"))
        title.grid(row=0, column=0, sticky="w")
        self.ui_elements["title"] = title

        subtitle = ctk.CTkLabel(
            header,
            text="Easily understand your prescription and health report in a clear, simple way.",
            font=ctk.CTkFont(family="Segoe UI", size=12),
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(4, 8))
        self.ui_elements["subtitle"] = subtitle

        sep = ctk.CTkFrame(header, height=1, fg_color="#D6EFEA")
        sep.grid(row=2, column=0, sticky="ew", pady=(8, 16))

    # ---------------------------- Role + Upload Section ---------------------------- #
    def create_role_and_upload(self, parent: ctk.CTkFrame) -> None:
        wrap = ctk.CTkFrame(parent, fg_color="transparent")
        wrap.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        wrap.grid_columnconfigure(0, weight=0)
        wrap.grid_columnconfigure(1, weight=1)

        role_label = ctk.CTkLabel(wrap, text="Role", font=ctk.CTkFont(size=12))
        role_label.grid(row=0, column=0, sticky="w")
        self.ui_elements["role_label"] = role_label

        role_menu = ctk.CTkOptionMenu(wrap, values=["Patient", "Pharmacist", "Doctor"], variable=self.selected_role)
        role_menu.grid(row=0, column=1, sticky="w", padx=(8, 24))

        # Upload card
        self.upload_card_frame = ctk.CTkFrame(wrap, corner_radius=16)
        self.upload_card_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=(12, 0))
        self.upload_card_frame.grid_columnconfigure(0, weight=1)
        self.upload_card_frame.grid_columnconfigure(1, weight=1)

        upload_btn = ctk.CTkButton(self.upload_card_frame, text="📸 Upload / Scan Prescription", command=self.on_upload_click)
        upload_btn.grid(row=0, column=0, sticky="ew", padx=(16, 8), pady=(20, 8))
        self.ui_elements["upload_btn"] = upload_btn

        dnd_btn = ctk.CTkButton(self.upload_card_frame, text="📂 Drag & Drop File (Coming Soon)", fg_color="transparent", border_width=1)
        dnd_btn.grid(row=0, column=1, sticky="ew", padx=(8, 16), pady=(20, 8))
        self.ui_elements["dnd_btn"] = dnd_btn

        self.file_label = ctk.CTkLabel(self.upload_card_frame, textvariable=self.selected_file_path)
        self.file_label.grid(row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 8))

        analyze_btn = ctk.CTkButton(self.upload_card_frame, text="Analyze Prescription", command=self.on_analyze_click)
        analyze_btn.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(4, 16))
        self.ui_elements["analyze_btn"] = analyze_btn

    def _draw_upload_card(self, canvas: tk.Canvas) -> None:
        canvas.delete("card")
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w < 10 or h < 10:
            return
        r = 16
        # Shadow (teal-tinted)
        rounded_rect(canvas, 8, 8, w - 8, h - 8, r, fill="#CBF3ED", outline="", tags=("card",))
        # Card
        rounded_rect(canvas, 0, 0, w - 16, h - 16, r, fill="#F5FFFD", outline="#D6EFEA", tags=("card",))

    def on_upload_click(self) -> None:
        filetypes = (
            ("Images", "*.png *.jpg *.jpeg"),
            ("PDF files", "*.pdf"),
            ("All files", "*.*"),
        )
        path = fd.askopenfilename(title="Select prescription file", filetypes=filetypes)
        if path:
            self.selected_file_path.set(path)
            if self.backend:
                try:
                    self.backend.upload_file(path)
                except Exception as exc:
                    mb.showerror("Upload Failed", str(exc))

    # ---------------------------- Extracted Info Section ---------------------------- #
    def create_info_section(self, parent: ctk.CTkFrame) -> None:
        section = ctk.CTkFrame(parent, corner_radius=12)
        section.grid(row=2, column=0, sticky="nsew")
        parent.grid_rowconfigure(2, weight=1)
        section.grid_columnconfigure(0, weight=1)

        header = ctk.CTkLabel(section, text="Extracted Information", font=ctk.CTkFont(size=14, weight="bold"))
        header.grid(row=0, column=0, sticky="w", padx=8, pady=(8, 4))
        self.ui_elements["extracted_info_header"] = header

        scroll = ctk.CTkScrollableFrame(section, corner_radius=8, height=260)
        scroll.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        scroll.grid_columnconfigure(1, weight=1)

        # Grid placeholders with alternating row backgrounds
        fields = [
            ("Medicine Name & Purpose", "medicine_purpose"),
            ("Disease & Stage", "disease_stage"),
            ("Generic Alternatives", "generic_alternatives"),
            ("Simple Explanation", "simple_explanation"),
        ]

        self.info_values = {}
        self.info_labels = {}  # Store label references for translation
        for i, (label_text, key) in enumerate(fields):
            lbl = ctk.CTkLabel(scroll, text=label_text, font=ctk.CTkFont(size=12, weight="bold"))
            lbl.grid(row=i, column=0, sticky="nw", padx=12, pady=10)
            self.info_labels[key] = lbl  # Store for translation

            placeholder = ""
            val = ctk.CTkLabel(scroll, text=placeholder, justify="left", wraplength=400)
            val.grid(row=i, column=1, sticky="nw", padx=12, pady=10)
            self.info_values[key] = val

            # Update wrapping when scroll area resizes
            def _update_wrap(event, label_widget=val):
                if event.width > 0:
                    wrap_w = max(event.width - 280, 200)
                    label_widget.configure(wraplength=wrap_w)
            scroll.bind("<Configure>", _update_wrap)

    # ---------------------------- Accessibility Bar + Summary ---------------------------- #
    def create_accessibility_bar(self, parent: ctk.CTkFrame) -> None:
        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.grid(row=3, column=0, sticky="ew", pady=(12, 8))
        bar.grid_columnconfigure(2, weight=1)

        lang_label = ctk.CTkLabel(bar, text="Language")
        lang_label.grid(row=0, column=0, sticky="w")
        self.ui_elements["lang_label"] = lang_label

        lang_menu = ctk.CTkOptionMenu(bar, values=["English", "Hindi", "Marathi", "Tamil"], variable=self.selected_language)
        lang_menu.grid(row=0, column=1, sticky="w", padx=(8, 16))

        self.voice_btn = ctk.CTkButton(bar, text="🔊 Play Voice Summary", command=self.on_play_voice)
        self.voice_btn.grid(row=0, column=2, sticky="w")
        self.ui_elements["voice_btn"] = self.voice_btn

        self.summary_btn = ctk.CTkButton(parent, text="View Summary", command=self.on_view_summary)
        self.summary_btn.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        self.ui_elements["summary_btn"] = self.summary_btn

    def on_play_voice(self) -> None:
        if not self.backend:
            print("Play voice summary (placeholder)")
            return
        print(self.backend.voice_summary())

    def _update_info_panel(self, view: dict) -> None:
        if not view:
            return
        self.current_view = view  # Store for translation
        self._refresh_info_panel()
    
    def _refresh_info_panel(self) -> None:
        """Refresh info panel with current view and current language"""
        if not self.current_view:
            return
        
        lang = self.selected_language.get()
        translations = self.backend.get_translations(lang) if self.backend else {}
        
        mp = self.current_view.get("medicine_purpose", "")
        ds = self.current_view.get("disease_stage", "")
        alts = self.current_view.get("generic_alternatives", [])
        exp = self.current_view.get("explanation", "") or self.current_view.get("simple_explanation", "")
        
        # Translate content if not English
        if self.backend and lang.lower() != "english":
            mp = self.backend.translate_content(mp, lang)
            ds = self.backend.translate_content(ds, lang)
            exp = self.backend.translate_content(exp, lang)
            # Translate alternatives
            if isinstance(alts, (list, tuple)):
                translated_alts = []
                for alt in alts:
                    translated_alt = self.backend.translate_content(str(alt), lang)
                    translated_alts.append(translated_alt)
                alts = translated_alts
        
        # Update all fields
        if self.info_values.get("medicine_purpose"):
            self.info_values["medicine_purpose"].configure(text=mp or translations.get("no_medication", "No medication information"))
        if self.info_values.get("disease_stage"):
            self.info_values["disease_stage"].configure(text=ds or translations.get("no_diagnosis", "No diagnosis information"))
        if isinstance(alts, (list, tuple)):
            alts_text = ", ".join([str(a) for a in alts]) if alts else translations.get("no_alternatives", "No generic alternatives available")
        else:
            alts_text = str(alts) if alts else translations.get("no_alternatives", "No generic alternatives available")
        if self.info_values.get("generic_alternatives"):
            self.info_values["generic_alternatives"].configure(text=alts_text)
        if self.info_values.get("simple_explanation"):
            self.info_values["simple_explanation"].configure(text=exp or translations.get("no_explanation", "No explanation available"))
    
    def _on_language_change(self, *args) -> None:
        """Update all UI text when language changes"""
        lang = self.selected_language.get()
        if not self.backend:
            return
        
        translations = self.backend.get_translations(lang)
        
        # Update all UI elements
        if "title" in self.ui_elements:
            self.ui_elements["title"].configure(text=translations.get("title", "Prescription Analyzer"))
        if "subtitle" in self.ui_elements:
            self.ui_elements["subtitle"].configure(text=translations.get("subtitle", ""))
        if "role_label" in self.ui_elements:
            self.ui_elements["role_label"].configure(text=translations.get("role", "Role"))
        if "upload_btn" in self.ui_elements:
            self.ui_elements["upload_btn"].configure(text=translations.get("upload_scan", "📸 Upload / Scan Prescription"))
        if "dnd_btn" in self.ui_elements:
            self.ui_elements["dnd_btn"].configure(text=translations.get("drag_drop", "📂 Drag & Drop File (Coming Soon)"))
        if "analyze_btn" in self.ui_elements:
            self.ui_elements["analyze_btn"].configure(text=translations.get("analyze", "Analyze Prescription"))
        if "extracted_info_header" in self.ui_elements:
            self.ui_elements["extracted_info_header"].configure(text=translations.get("extracted_info", "Extracted Information"))
        if "lang_label" in self.ui_elements:
            self.ui_elements["lang_label"].configure(text=translations.get("language", "Language"))
        if "voice_btn" in self.ui_elements:
            self.ui_elements["voice_btn"].configure(text=translations.get("play_voice", "🔊 Play Voice Summary"))
        if "summary_btn" in self.ui_elements:
            self.ui_elements["summary_btn"].configure(text=translations.get("view_summary", "View Summary"))
        if "disclaimer" in self.ui_elements:
            self.ui_elements["disclaimer"].configure(text=translations.get("disclaimer", ""))
        
        # Update info section labels
        if "medicine_purpose" in self.info_labels:
            self.info_labels["medicine_purpose"].configure(text=translations.get("medicine_purpose", "Medicine Name & Purpose"))
        if "disease_stage" in self.info_labels:
            self.info_labels["disease_stage"].configure(text=translations.get("disease_stage", "Disease & Stage"))
        if "generic_alternatives" in self.info_labels:
            self.info_labels["generic_alternatives"].configure(text=translations.get("generic_alternatives", "Generic Alternatives"))
        if "simple_explanation" in self.info_labels:
            self.info_labels["simple_explanation"].configure(text=translations.get("simple_explanation", "Simple Explanation"))
        
        # Refresh info panel content
        self._refresh_info_panel()
        
        # Update file label default text
        if lang.lower() != "english":
            default_text = translations.get("no_file", "No file selected")
        else:
            default_text = "No file selected"
        if not self.selected_file_path.get() or self.selected_file_path.get() == "No file selected":
            self.selected_file_path.set(default_text)

    def on_view_summary(self) -> None:
        summary_popup = tk.Toplevel(self.root)
        lang = self.selected_language.get()
        translations = self.backend.get_translations(lang) if self.backend else {}
        summary_title = translations.get("view_summary", "Summary")
        
        summary_popup.title(summary_title)
        center_window(summary_popup, 600, 400)
        ctk.CTkLabel(summary_popup, text=summary_title, font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=16, pady=(16, 8))
        text = tk.Text(summary_popup, wrap="word")
        text.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        summary = self.backend.get_summary() if self.backend else ""
        if self.backend and lang and lang.lower() != "english":
            try:
                summary = self.backend.translate_summary(lang)
            except Exception:
                pass
        no_summary_text = translations.get("no_explanation", "No summary available.")
        text.insert("1.0", summary or no_summary_text)
        text.configure(state="disabled")

    def on_analyze_click(self) -> None:
        file_path = self.selected_file_path.get().strip()
        if not file_path or file_path == "No file selected":
            mb.showwarning("No File", "Please upload a prescription image or PDF first.")
            return
        if not self.backend:
            mb.showwarning("Backend Missing", "Backend not available.")
            return
        try:
            role = self.selected_role.get()
            view = self.backend.process_data(role=role)
            self._update_info_panel(view)
            mb.showinfo("Analysis Complete", "Results have been updated.")
        except Exception as exc:
            mb.showerror("Analysis Failed", str(exc))
            return

    # ---------------------------- Footer ---------------------------- #
    def create_footer(self, parent: ctk.CTkFrame) -> None:
        footer = ctk.CTkFrame(parent, fg_color="transparent")
        footer.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        footer.grid_columnconfigure(0, weight=1)
        disclaimer = (
            "This system provides only informational summaries. Please consult a licensed doctor for medical advice."
        )
        lbl = ctk.CTkLabel(footer, text=disclaimer)
        lbl.grid(row=0, column=0, sticky="ew", pady=(8, 0))
        self.ui_elements["disclaimer"] = lbl


# ---------------------------- Entrypoint ---------------------------- #
def setup_ui() -> PrescriptionAnalyzerApp:
    root = ctk.CTk()
    app = PrescriptionAnalyzerApp(root)
    return app


def main() -> None:
    app = setup_ui()
    app.root.mainloop()


if __name__ == "__main__":
    main()

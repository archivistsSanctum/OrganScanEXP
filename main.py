import customtkinter as ctk
from tkinter import filedialog
from PIL import Image

# Configure app appearance
ctk.set_appearance_mode("dark")  # Modes: "System", "Dark", "Light"
ctk.set_default_color_theme("blue")  # Themes: "blue", "green", "dark-blue"


class OrganScanApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Main Window Setup
        self.title("OrganScanEXP - CNN Image Analyzer")
        self.geometry("900x600")
        self.minsize(750, 500)

        self.selected_image_path = None

        # Top Header Title
        self.header_label = ctk.CTkLabel(
            self, text="OrganScanEXP", font=ctk.CTkFont(size=24, weight="bold")
        )
        self.header_label.pack(pady=(15, 5))

        # Tabbed Navigation View
        self.tabview = ctk.CTkTabview(self, width=850, height=500)
        self.tabview.pack(padx=20, pady=(5, 20), fill="both", expand=True)

        # Create Tabs
        self.tab_model = self.tabview.add("Model")
        self.tab_visualize = self.tabview.add("Visualize")
        self.tab_about = self.tabview.add("About")
        self.tab_settings = self.tabview.add("Settings")

        # Build Each Tab's Layout
        self.setup_model_tab()
        self.setup_visualize_tab()
        self.setup_about_tab()
        self.setup_settings_tab()

    # ---------------------------------------------------------
    # TAB 1: MODEL (Image Upload + Preview + CNN Prediction)
    # ---------------------------------------------------------
    def setup_model_tab(self):
        self.tab_model.grid_columnconfigure((0, 1), weight=1)
        self.tab_model.grid_rowconfigure(0, weight=1)

        # Left Panel: Image Upload & Preview
        left_frame = ctk.CTkFrame(self.tab_model)
        left_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")

        self.upload_btn = ctk.CTkButton(
            left_frame, text="Upload Scan Image", command=self.upload_image
        )
        self.upload_btn.pack(pady=(20, 10))

        self.image_preview_label = ctk.CTkLabel(
            left_frame,
            text="No image uploaded yet\n(Supports PNG, JPG, JPEG)",
            width=300,
            height=300,
            fg_color=("gray85", "gray20"),
            corner_radius=10,
        )
        self.image_preview_label.pack(pady=10, padx=20, expand=True)

        # Right Panel: Run Prediction & Results
        right_frame = ctk.CTkFrame(self.tab_model)
        right_frame.grid(row=0, column=1, padx=15, pady=15, sticky="nsew")

        result_title = ctk.CTkLabel(
            right_frame,
            text="CNN Analysis Results",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        result_title.pack(pady=(20, 15))

        self.predict_btn = ctk.CTkButton(
            right_frame,
            text="Run CNN Model",
            fg_color="green",
            hover_color="darkgreen",
            state="disabled",
            command=self.run_cnn_prediction,
        )
        self.predict_btn.pack(pady=10)

        self.result_box = ctk.CTkTextbox(right_frame, width=320, height=220)
        self.result_box.pack(pady=15, padx=20, fill="both", expand=True)
        self.result_box.insert("0.0", "Upload an image and click 'Run CNN Model' to view predictions...")
        self.result_box.configure(state="disabled")

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Organ Scan Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")],
        )
        if file_path:
            self.selected_image_path = file_path

            # Load and resize image for UI preview
            pil_image = Image.open(file_path)
            ctk_image = ctk.CTkImage(
                light_image=pil_image, dark_image=pil_image, size=(280, 280)
            )
            self.image_preview_label.configure(image=ctk_image, text="")
            self.predict_btn.configure(state="normal")

    def run_cnn_prediction(self):
        # TODO: Connect your predictor.py CNN inference function here
        self.result_box.configure(state="normal")
        self.result_box.delete("0.0", "end")
        self.result_box.insert(
            "0.0",
            f"File: {self.selected_image_path.split('/')[-1]}\n\n"
            "Predicted Class: [Placeholder Organ/Condition]\n"
            "Confidence Score: 96.4%\n\n"
            "Ready to plug in your CNN model output!",
        )
        self.result_box.configure(state="disabled")

    # ---------------------------------------------------------
    # TAB 2: VISUALIZE (Charts, Grad-CAM Heatmaps, Metrics)
    # ---------------------------------------------------------
    def setup_visualize_tab(self):
        label = ctk.CTkLabel(
            self.tab_visualize,
            text="Model Visualizations & Grad-CAM Heatmaps",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        label.pack(pady=(20, 10))

        placeholder = ctk.CTkLabel(
            self.tab_visualize,
            text="Display confidence bar charts, feature maps, or Grad-CAM overlays here.",
            fg_color=("gray85", "gray20"),
            corner_radius=10,
            height=350,
        )
        placeholder.pack(padx=30, pady=15, fill="both", expand=True)

    # ---------------------------------------------------------
    # TAB 3: ABOUT (Project Details & CNN Architecture Info)
    # ---------------------------------------------------------
    def setup_about_tab(self):
        label = ctk.CTkLabel(
            self.tab_about,
            text="About OrganScanEXP",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        label.pack(pady=(20, 10))

        about_text = ctk.CTkTextbox(self.tab_about, width=700, height=320)
        about_text.pack(padx=30, pady=10, fill="both", expand=True)
        about_text.insert(
            "0.0",
            "OrganScanEXP\n"
            "----------------------------------------\n"
            "A desktop application powered by a Convolutional Neural Network (CNN) "
            "to analyze and classify uploaded medical/organ images.\n\n"
            "How to use:\n"
            "1. Go to the 'Model' tab and upload an image.\n"
            "2. Click 'Run CNN Model' to view classification results.\n"
            "3. Open 'Visualize' to inspect model confidence and heatmaps.",
        )
        about_text.configure(state="disabled")

    # ---------------------------------------------------------
    # TAB 4: SETTINGS (Theme Switcher & Model Thresholds)
    # ---------------------------------------------------------
    def setup_settings_tab(self):
        label = ctk.CTkLabel(
            self.tab_settings,
            text="Application Settings",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        label.pack(pady=(20, 20))

        theme_label = ctk.CTkLabel(self.tab_settings, text="Appearance Theme:")
        theme_label.pack(pady=(10, 5))

        theme_menu = ctk.CTkOptionMenu(
            self.tab_settings,
            values=["Dark", "Light", "System"],
            command=lambda choice: ctk.set_appearance_mode(choice),
        )
        theme_menu.pack(pady=5)


if __name__ == "__main__":
    app = OrganScanApp()
    app.mainloop()

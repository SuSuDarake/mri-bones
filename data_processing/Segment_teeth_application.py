import tkinter as tk
from tkinter import filedialog
import pydicom
from PIL import Image, ImageTk, ImageDraw
import os
import json
import pandas as pd

class Application:
    def __init__(self, master):
        self.master = master
        self.master.title("Correction de Masque DICOM")

        # Variables
        self.current_dicom_index = 0
        self.current_body_part_index = 0
        self.dicoms = []
        self.body_parts = []
        self.masks = []
        self.modified_images = []  # Liste pour stocker les images modifiées
        self.dicom_folder = ""
        self.mask_folder = []
        self.dicom_files = []
        self.mask_files = []

        # UI Elements
        self.canvas = tk.Canvas(self.master)
        self.canvas.pack(expand=tk.YES, fill=tk.BOTH)

        self.body_part_label = tk.Label(self.master, text="Partie du corps: ")
        self.body_part_label.pack()

        # Buttons
        self.prev_button = tk.Button(self.master, text="Précédent", command=self.show_prev)
        self.prev_button.pack(side=tk.LEFT)

        self.next_button = tk.Button(self.master, text="Suivant", command=self.show_next)
        self.next_button.pack(side=tk.RIGHT)

        self.save_button = tk.Button(self.master, text="Enregistrer l'image", command=self.save_image)
        self.save_button.pack(side=tk.BOTTOM)

        # self.load_data_button = tk.Button(self.master, text="Charger les données", command=self.load_data)
        # self.load_data_button.pack(side=tk.BOTTOM)

        # Binding Mouse Events
        self.canvas.bind("<B1-Motion>", self.paint_mask)
        self.canvas.bind("<B3-Motion>", self.erase_mask)
        
        self.right_button_pressed = False
        #self.canvas.bind("<ButtonRelease-1>", self.release)

        # Set initial state
        self.load_data()

    def load_data(self):
        main_folder = '/home/lchallie/Documents/Datasets/mounted_mri_bones/processed/segmented/'
        with open(os.path.join(main_folder, 'empty_teeth.txt'), 'r') as file:
            empty_teeth = file.read()
            empty_teeth = empty_teeth.split('\n')
        
        
        
        
        
        
        for gender in ['male', 'female']:
            for sid in os.listdir(os.path.join(main_folder, gender)):
                if sid not in empty_teeth:
                    continue
                path_patient = os.path.join(main_folder, gender, sid)
        
                dicom_folder = os.path.join(path_patient, "png")
                mask_folder = os.path.join(path_patient,  'Teeth')

                mask_files = sorted([os.path.join(mask_folder, f) for f in os.listdir(mask_folder) if f.endswith(".png") and int(f[:-4])>70 and int(f[:-4])<85])
                
                dicom_files = sorted([os.path.join(dicom_folder,f) for f in os.listdir(dicom_folder) if f.endswith(".png")  and int(f[:-4])>70 and int(f[:-4])<85])
                
                
                self.body_parts.append(sid)
                self.dicoms.append([Image.open(f) for f in dicom_files])
                self.masks.append([Image.open(f) for f in mask_files])
                self.modified_images.append([None]*len(mask_files))  # Ajouter une image modifiée par défaut
                # self.dicom_folder = dicom_folder
                self.mask_folder.append([mask_folder]*len(mask_files))
                
                self.mask_files.append(mask_files)
                
            
        self.show_current()

    def show_current(self):
        
        dicom_image = self.dicoms[self.current_body_part_index][self.current_dicom_index]
    
        # Créer un masque où seuls les pixels blancs (valeur 255) sont conservés
        mask_image = self.masks[self.current_body_part_index][self.current_dicom_index].convert("L")
        mask_image = mask_image.point(lambda p: p == 255 and 255)
    
        # Superposer le masque sur l'image DICOM en utilisant le masque
        dicom_image.paste(mask_image, (0, 0), mask=mask_image)
        
        self.scale_factor=5
        resized_image = dicom_image.resize((dicom_image.width * self.scale_factor, dicom_image.height * self.scale_factor), Image.Resampling.LANCZOS)

        # Afficher l'image résultante
        
        #self.tk_image = ImageTk.PhotoImage(dicom_image)
        self.tk_image = ImageTk.PhotoImage(resized_image)
        self.canvas.config(width=self.tk_image.width(), height=self.tk_image.height())
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
    
        # Mettre à jour le label de la partie du corps
        self.body_part_label.config(text="Image: {}".format(self.mask_files[self.current_body_part_index][self.current_dicom_index]))



    def show_prev(self):
        if self.current_dicom_index > 0:
            self.current_dicom_index -= 1
            self.canvas.delete('all')
            self.show_current()
        elif self.current_body_part_index!=0:
            self.current_body_part_index-=1
            self.current_dicom_index=len(self.masks[self.current_body_part_index])-1
            self.canvas.delete('all')
            self.show_current()

    def show_next(self):
        if self.current_dicom_index < len(self.dicoms[self.current_body_part_index]) - 1:
            self.current_dicom_index += 1
            self.canvas.delete('all')
            self.show_current()
        elif self.current_body_part_index<len(self.body_parts)-1:
            self.current_body_part_index+=1
            self.current_dicom_index=0
            self.canvas.delete('all')
            self.show_current()

    def paint_mask(self, event):
        x, y = event.x, event.y
        canvas_x = self.canvas.canvasx(x)
        canvas_y = self.canvas.canvasy(y)

        # Dessiner l'ellipse à la position correcte
        self.canvas.create_oval(canvas_x-5, canvas_y-5, canvas_x + 5, canvas_y + 5, fill="white", width=10, outline="white")


        # Mettre à jour l'image modifiée
        self.update_modified_image()

    def erase_mask(self, event):
        x, y = event.x, event.y
        canvas_x = self.canvas.canvasx(x)
        canvas_y = self.canvas.canvasy(y)
        if self.right_button_pressed:
            tag="erase_mask"
        # Dessiner l'ellipse à la position correcte
            self.canvas.create_oval(canvas_x-5, canvas_y-5, canvas_x + 5, canvas_y + 5, fill="black", width=10, outline="black",tags=tag)
    
    
            # Mettre à jour l'image modifiée
            self.erase_modified_image(tag)

    def update_modified_image(self):
        dicom_image = self.dicoms[self.current_body_part_index][self.current_dicom_index]
        mask_image = Image.new("L", dicom_image.size, color=0)  # Créer un masque vide (tout noir)
        draw = ImageDraw.Draw(mask_image)

        # Dessiner les modifications sur le masque
        # Notez que cette logique peut être améliorée en fonction de vos besoins spécifiques
        for item in self.canvas.find_all():
            coords = self.canvas.coords(item)
            if coords!=[0.0,0.0]:
                x, y = coords[0]/self.scale_factor, coords[1]/self.scale_factor
                draw.ellipse((x-1, y-1, x + 2, y + 2), fill="white")

        # Superposer le masque sur l'image DICOM
        combined_image = Image.alpha_composite(dicom_image.convert("RGBA"), mask_image.convert("RGBA"))

        # Enregistrer l'image modifiée dans la liste des images modifiées
        
        self.modified_images[self.current_body_part_index][self.current_dicom_index] = combined_image
        
        
    def erase_modified_image(self,tag):
        dicom_image = Image.fromarray(self.dicoms[self.current_body_part_index][self.current_dicom_index].pixel_array)
        mask_image = Image.new("L", dicom_image.size, color=0)  # Créer un masque vide (tout noir)
        draw = ImageDraw.Draw(mask_image)

        # Dessiner les modifications sur le masque
        # Notez que cette logique peut être améliorée en fonction de vos besoins spécifiques
        for item in self.canvas.find_withtag(tag):
            coords = self.canvas.coords(item)
            if coords!=[0.0,0.0]:
                x, y = coords[0]/self.scale_factor, coords[1]/self.scale_factor
                draw.ellipse((x-1, y-1, x + 2, y + 2), fill="black")

        # Superposer le masque sur l'image DICOM
        combined_image = Image.alpha_composite(dicom_image.convert("RGBA"), mask_image.convert("RGBA"))

        # Enregistrer l'image modifiée dans la liste des images modifiées
        
        self.modified_images[self.current_body_part_index][self.current_dicom_index] = combined_image

    def save_image(self):
        
        if self.modified_images[self.current_body_part_index][self.current_dicom_index] is not None:
            
            mask_path = self.mask_files[self.current_body_part_index][self.current_dicom_index]
            print(mask_path)
            
            # dicom_data = self.dicoms[self.current_body_part_index][self.current_dicom_index]
            
            # original_size_image = self.modified_images[self.current_body_part_index].resize((dicom_data.Columns, dicom_data.Rows), Image.ANTIALIAS)
            # #original_size_image.save(mask_path)
            
            self.modified_images[self.current_body_part_index][self.current_dicom_index].convert('L').save(mask_path)
            
    def button_press(self, event):
        # Fonction pour détecter le maintien du bouton droit enfoncé
        if event.num == 3:
            self.right_button_pressed = True

    def button_release(self, event):
        # Fonction pour détecter le relâchement du bouton droit
        if event.num == 3:
            self.right_button_pressed = False

if __name__ == "__main__":
    root = tk.Tk()
    app = Application(root)
    root.mainloop()
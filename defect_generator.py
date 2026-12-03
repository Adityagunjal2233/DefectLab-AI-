from PIL import Image, ImageDraw, ImageFilter
import random, math

def make_demo_defect(image, defect_type="Scratch", texture_image=None):
    """Create an illustrative defect overlay. This is a demo, not a trained model."""
    base = image.convert("RGB").copy()
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    random.seed()
    count = max(3, min(18, (w*h)//45000))
    if defect_type == "Scratch":
        for _ in range(count):
            x, y = random.randrange(w), random.randrange(h)
            length = random.randint(max(12,w//15), max(20,w//4))
            ex = min(w-1, x+length)
            ey = max(0, min(h-1, y+random.randint(-8,8)))
            d.line((x,y,ex,ey), fill=(35,25,20,190), width=max(1,w//350))
            d.line((x,y-1,ex,ey-1), fill=(235,225,210,110), width=1)
    elif defect_type == "Crack":
        for _ in range(max(2,count//3)):
            x,y=random.randrange(w),random.randrange(h)
            pts=[(x,y)]
            for j in range(8):
                x=max(0,min(w-1,x+random.randint(-w//18,w//18)))
                y=max(0,min(h-1,y+random.randint(2,max(3,h//18))))
                pts.append((x,y))
            d.line(pts, fill=(25,20,18,220), width=max(2,w//250))
    elif defect_type == "Dent":
        for _ in range(count//2):
            x,y=random.randrange(w),random.randrange(h)
            r=random.randint(max(4,w//80),max(8,w//25))
            d.ellipse((x-r,y-r,x+r,y+r), fill=(40,40,40,55), outline=(15,15,15,140), width=2)
            d.arc((x-r//2,y-r//2,x+r,y+r), 190, 330, fill=(245,245,245,150), width=2)
    elif defect_type == "Hole":
        for _ in range(max(2,count//4)):
            x,y=random.randrange(w),random.randrange(h)
            r=random.randint(max(3,w//100),max(7,w//35))
            d.ellipse((x-r,y-r,x+r,y+r), fill=(12,12,12,230), outline=(190,190,190,160), width=2)
    else:
        for _ in range(count*2):
            x,y=random.randrange(w),random.randrange(h)
            r=random.randint(2,max(3,w//90))
            d.ellipse((x-r,y-r,x+r,y+r), fill=(130,95,45,155))
    if texture_image is not None:
        tex=texture_image.convert("RGB").resize((w,h)).convert("RGBA")
        tex.putalpha(35)
        base=Image.alpha_composite(base.convert("RGBA"),tex)
    result=Image.alpha_composite(base.convert("RGBA"), overlay.filter(ImageFilter.GaussianBlur(0.35)))
    return result.convert("RGB")

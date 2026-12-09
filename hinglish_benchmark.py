"""Author-curated Hinglish sanity benchmark (NOT a public benchmark).
Labels: hinglish (Hindi+English mixed), hindi_roman (pure romanised Hindi), english."""
import os, csv
HINGLISH = [
"Kal meeting 5 baje hai, please time pe aana","Mujhe ek coffee chahiye, bahut tired hu aaj",
"Yaar ye assignment kal tak submit karna hai","Office se nikal gaya hu, traffic bahut zyada hai",
"Bhai tu mera phone charger le aana please","Wifi ka password kya hai? Mera internet nahi chal raha",
"Mom ne bola dinner ready hai, jaldi aa jao","Aaj ka match dekha? Last over mein kya game tha",
"Mujhe lagta hai ye plan thoda risky hai","Exam ke liye bahut tension ho rahi hai yaar",
"Please mujhe notes bhej do, main kal class miss kar gaya","Train late hai, platform pe wait kar raha hu",
"Is movie ka review bahut accha hai, weekend pe dekhte hain","Salary credit nahi hui abhi tak, bank se check karna padega",
"Doctor ne kaha hai ki medicine time pe lena","Tum log trip ke liye ready ho? Booking kal karni hai",
"Mera laptop hang ho gaya, kuch samajh nahi aa raha","Party mein sab log aa rahe hain, tum bhi join karo",
"Bro ye video dekh, ekdum mast hai","Password reset karne ke liye link pe click karo",
"Mujhe parso tak payment karna hai","Boss ne bola ki report aaj hi send karni hai",
"Kya tum free ho? Ek important call karni hai","Battery low hai, phone switch off ho jayega",
"Class cancel ho gayi, ab ghar ja raha hu","Aaj weather bahut accha hai, chalo walk pe chalte hain",
"Ye shirt bahut costly hai, discount milega kya","Delivery boy ko address samajh nahi aaya",
"Meri flight kal subah hai, airport 4 baje pahunchna hai","Presentation ready hai, bas slides final karni hain",
"Tumhara birthday gift mil gaya mujhe, thank you so much","Network problem hai, call drop ho rahi hai",
"Sir ne kaha project deadline next week hai","Mujhe ye app bilkul pasand nahi aaya, bahut slow hai",
"Lunch ke baad meeting rakhte hain, theek hai na","Dad ko hospital le jana hai, cab book kar do",
"Bhai exam ka result aa gaya kya","Aaj gym nahi gaya, bahut lazy feel ho raha tha",
"Ye problem solve karne mein kitna time lagega","Subah se kuch kha nahi, bahut hungry hu",
]
HINDI_ROMAN = [
"Mujhe aaj bazaar jana hai","Kal main ghar par nahi rahunga","Aap kaise hain, sab theek hai na",
"Yeh kitab bahut achhi hai","Humein subah jaldi uthna hai","Meri maa khana bana rahi hain",
"Tum kahan ja rahe ho abhi","Is baar barish bahut zyada hui","Mujhe chai pasand hai lekin coffee nahi",
"Kal humne mandir mein puja ki","Woh apne dost ke ghar gaya hai","Aapka naam kya hai aur aap kahan rehte hain",
"Bachche school se abhi aaye hain","Mujhe nahi pata ki kya karna chahiye","Rasta bahut lamba aur thaka dene wala tha",
"Hum sab milkar tyohar manate hain","Dukaan subah nau baje khulti hai","Pitaji ne mujhe naya phone diya",
"Aaj raat ko khana jaldi kha lenge","Mera bhai dilli mein naukri karta hai",
]
ENGLISH = [
"Please send me the report by tomorrow evening","I am going to the market to buy vegetables",
"The meeting has been moved to three o'clock","Can you help me with this assignment",
"My phone battery is almost dead","We are planning a trip to the mountains this weekend",
"Do you know where the nearest bus stop is","I will call you after dinner",
"The weather today is very pleasant","She forgot her umbrella at the office",
"He is studying for the final exam","Thank you so much for your help",
"The train arrives at platform number four","I need to renew my passport next month",
"Let us have lunch together on Friday","The package was delivered this morning",
"What time does the movie start tonight","I have to pay the electricity bill today",
"Our team won the match yesterday","Could you please share the meeting link",
]
def rows():
    return ([(t,"hinglish") for t in HINGLISH]+[(t,"hindi_roman") for t in HINDI_ROMAN]
            +[(t,"english") for t in ENGLISH])
if __name__=="__main__":
    p=os.path.join(os.path.dirname(os.path.abspath(__file__)),"data","hinglish_benchmark.csv")
    with open(p,"w",encoding="utf-8",newline="") as f:
        w=csv.writer(f); w.writerow(["text","label"]); w.writerows(rows())
    print(len(rows()),"sentences ->",p)

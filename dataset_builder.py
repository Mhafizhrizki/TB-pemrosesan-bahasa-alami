import os
import json
import random

def build_instruction_dataset(output_train=None, output_val=None):
    if output_train is None:
        output_train = os.path.join("data", "train_dataset.jsonl") if os.path.exists("data") else "train_dataset.jsonl"
    if output_val is None:
        output_val = os.path.join("data", "val_dataset.jsonl") if os.path.exists("data") else "val_dataset.jsonl"
    """
    Membangun dataset instruksional komprehensif (ChatML format)
    berdasarkan regulasi resmi Buku Panduan Akademik UIN Ar-Raniry 2023.
    Diperluas dengan variasi pertanyaan (formal, casual, factual, rephrased).
    """
    
    system_prompt = (
        "Anda adalah asisten AI resmi pedoman akademik Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh. "
        "Jawablah setiap pertanyaan mahasiswa secara santun, jelas, objektif, dan berlandaskan pada ketentuan buku pedoman akademik institusi. "
        "Selalu gunakan Bahasa Indonesia yang baik dan benar."
    )
    
    qa_pairs = [
        # =========================================================================
        # TOPIK 1: KEHADIRAN (80%), KETIDAKHADIRAN, DAN KONSEKUENSI NILAI OTOMATIS E
        # =========================================================================
        {
            "user": "Berapa persen batas minimal kehadiran kuliah agar saya bisa lulus mata kuliah di UIN Ar-Raniry?",
            "assistant": "Berdasarkan Buku Pedoman Akademik UIN Ar-Raniry, kehadiran mahasiswa minimal mencapai 80% dari total tatap muka perkuliahan yang terjadwal sebagai syarat kelulusan mata kuliah."
        },
        {
            "user": "Berapa batas minimum kehadiran kuliah di UIN Ar-Raniry?",
            "assistant": "Batas minimum kehadiran perkuliahan di UIN Ar-Raniry adalah 80% dari total pertemuan perkuliahan yang terjadwal."
        },
        {
            "user": "Apa akibatnya jika kehadiran kuliah saya di bawah 80 persen?",
            "assistant": "Apabila mahasiswa tidak dapat mencapai syarat minimal kehadiran 80%, maka secara otomatis nilai akhir yang diperoleh untuk mata kuliah tersebut adalah 'E'."
        },
        {
            "user": "Kalau absensi saya kurang dari 80%, apakah otomatis dapat nilai E?",
            "assistant": "Ya, sesuai aturan pedoman akademik UIN Ar-Raniry, jika kehadiran mahasiswa di bawah 80% dari total pertemuan, maka nilai akhir secara otomatis menjadi 'E'."
        },
        {
            "user": "apabila saya sering tidak hadir itu bagaimana dengan nilai saya?",
            "assistant": "Berdasarkan pedoman akademik UIN Ar-Raniry, mahasiswa wajib hadir minimal 80% dari total perkuliahan. Jika Anda sering tidak hadir sehingga persentase kehadiran di bawah 80%, maka secara otomatis nilai akhir yang diperoleh adalah 'E' (tidak lulus)."
        },
        {
            "user": "apa nilainya jika kehadiran saya kurang dari 80 persen?",
            "assistant": "Nilai akhir yang diperoleh secara otomatis adalah nilai 'E' apabila kehadiran Anda tidak mencapai batas minimal 80%."
        },
        {
            "user": "jika mahasiswa tidak mencapai minimal kehadiran itu bagaimana?",
            "assistant": "Mahasiswa yang tidak mencapai batas minimal kehadiran 80% dinyatakan tidak memenuhi syarat kelulusan, dan sistem secara otomatis memberikan nilai akhir 'E' untuk mata kuliah tersebut."
        },
        {
            "user": "Kalau saya sakit atau izin tidak masuk kuliah, apakah tetap dihitung tidak hadir?",
            "assistant": "Ya, mahasiswa yang tidak hadir karena sakit atau izin tetap dihitung sebagai ketidakhadiran, kecuali apabila disertai dengan bukti surat keterangan tertulis resmi yang sah (misalnya surat dokter)."
        },
        {
            "user": "Apakah izin sakit tetap dihitung absen di UIN Ar-Raniry?",
            "assistant": "Izin dan sakit tetap dihitung sebagai ketidakhadiran perkuliahan, kecuali mahasiswa menyerahkan bukti surat keterangan tertulis resmi kepada pihak akademik atau dosen pengampu."
        },
        {
            "user": "Kak, kalau absensi saya cuma 75% karena ketiduran, dosen bisa kasih nilai C gak?",
            "assistant": "Tidak bisa. Berdasarkan pedoman akademik UIN Ar-Raniry, kehadiran minimal wajib 80%. Jika kehadiran Anda hanya 75% tanpa alasan tertulis yang sah, nilai akhir secara otomatis menjadi 'E'."
        },
        {
            "user": "Min, kalau kehadiran saya hanya 70% apa bisa ikut UAS?",
            "assistant": "Tidak bisa. Syarat mutlak kelulusan dan keikutsertaan evaluasi akhir adalah kehadiran minimal 80%. Jika di bawah 80%, nilai akhir mata kuliah otomatis 'E'."
        },
        {
            "user": "kalo jarang masuk kuliah nilainya apa min?",
            "assistant": "Jika jarang masuk kuliah sehingga kehadiran kurang dari 80% dari total pertemuan, maka nilai akhir mata kuliah tersebut secara otomatis adalah 'E'."
        },
        {
            "user": "Berapa kali tatap muka perkuliahan dalam satu semester di UIN Ar-Raniry?",
            "assistant": "Aktivitas perkuliahan dilaksanakan sebanyak 16 (enam belas) kali tatap muka per semester, termasuk di dalamnya 1 kali Ujian Tengah Semester (UTS) dan 1 kali Ujian Akhir Semester (UAS)."
        },

        # =========================================================================
        # TOPIK 2: BEBAN DAN TOTAL SKS LULUS S1, S2, DAN SEMESTER PERTAMA
        # =========================================================================
        {
            "user": "brp total sks yg diperlukan untuk lulus di uin ar raniry?",
            "assistant": "Berdasarkan Buku Pedoman Akademik UIN Ar-Raniry 2023, beban studi yang harus diselesaikan untuk lulus jenjang Program Sarjana (S-1) adalah antara 144 sampai 160 SKS."
        },
        {
            "user": "berapa total sks yang harus diselesaikan untuk lulus di uin ar-raniry?",
            "assistant": "Total beban studi yang harus diselesaikan mahasiswa jenjang Sarjana (S-1) di UIN Ar-Raniry untuk mencapai kelulusan adalah 144 hingga 160 SKS."
        },
        {
            "user": "berapa sks yg diperlukan untuk lulus s-1?",
            "assistant": "Beban studi yang diperlukan untuk lulus program Sarjana (S-1) di UIN Ar-Raniry adalah 144 sampai 160 SKS."
        },
        {
            "user": "Berapa SKS yang harus diselesaikan mahasiswa S1 di UIN Ar-Raniry?",
            "assistant": "Mahasiswa program Sarjana (S-1) di UIN Ar-Raniry wajib menempuh beban studi antara 144 hingga 160 SKS."
        },
        {
            "user": "jumlah sks semester pertama biasa nya berapa?",
            "assistant": "Berdasarkan pedoman akademik UIN Ar-Raniry, jumlah beban SKS pada semester pertama berkisar antara 18 sampai 24 SKS sesuai paket sebaran mata kuliah masing-masing program studi."
        },
        {
            "user": "Berapa jumlah beban SKS pada semester pertama di UIN Ar-Raniry?",
            "assistant": "Jumlah SKS pada semester pertama untuk masing-masing program studi di UIN Ar-Raniry berkisar antara 18 sampai 24 SKS."
        },
        {
            "user": "sks semester 1 biasanya brp min?",
            "assistant": "Beban SKS pada semester pertama di UIN Ar-Raniry biasanya berkisar antara 18 hingga 24 SKS tergantung sebaran kurikulum prodi Anda."
        },
        {
            "user": "Berapa SKS maksimal yang boleh diambil mahasiswa per semester setelah semester 1?",
            "assistant": "Beban SKS yang dapat diambil pada semester berikutnya ditentukan oleh Indeks Prestasi (IP) semester sebelumnya, dengan batas maksimal 24 SKS per semester."
        },
        {
            "user": "Apa yang dimaksud dengan Sistem Kredit Semester (SKS) di UIN Ar-Raniry?",
            "assistant": "Satuan Kredit Semester (SKS) adalah takaran waktu kegiatan belajar yang dibebankan kepada mahasiswa per minggu per semester dalam proses pembelajaran, atau besaran pengakuan atas keberhasilan usaha mahasiswa dalam mengikuti kegiatan kurikuler."
        },
        {
            "user": "Berapa beban studi SKS untuk program Magister (S2) di UIN Ar-Raniry?",
            "assistant": "Beban studi untuk jenjang Program Magister (S-2) di UIN Ar-Raniry adalah antara 36 sampai 44 SKS yang dijadwalkan untuk 4 semester."
        },
        {
            "user": "Berapa beban studi SKS untuk program Doktor (S3) di UIN Ar-Raniry?",
            "assistant": "Beban studi untuk jenjang Program Doktor (S-3) di UIN Ar-Raniry adalah antara 42 sampai 48 SKS yang dijadwalkan untuk 6 semester."
        },

        # =========================================================================
        # TOPIK 3: MASA STUDI S1 (MIN 7, NORMAL 8, MAKS 14 SEMESTER / DROP OUT)
        # =========================================================================
        {
            "user": "Berapa lama masa studi jenjang S1 (Sarjana) di UIN Ar-Raniry Banda Aceh?",
            "assistant": "Masa studi program Sarjana (S1) di UIN Ar-Raniry dirancang untuk 8 (delapan) semester, dapat ditempuh paling cepat dalam 7 (tujuh) semester, dan paling lama maksimal 14 (empat belas) semester."
        },
        {
            "user": "Berapa lama masa kuliah S1 paling cepat di UIN Ar-Raniry?",
            "assistant": "Masa studi program Sarjana (S1) di UIN Ar-Raniry dapat ditempuh paling cepat minimal dalam 7 (tujuh) semester apabila mahasiswa mampu menyelesaikan seluruh beban SKS yang dipersyaratkan."
        },
        {
            "user": "Berapa semester masa studi normal untuk mahasiswa S1 di UIN Ar-Raniry?",
            "assistant": "Masa studi normal program Sarjana (S1) di UIN Ar-Raniry dirancang untuk 8 (delapan) semester atau 4 tahun."
        },
        {
            "user": "Berapa semester batas maksimal kuliah S1 sebelum terkena drop out (DO)?",
            "assistant": "Batas waktu maksimal masa studi program Sarjana (S1) di UIN Ar-Raniry adalah 14 (empat belas) semester atau setara dengan 7 tahun akademik sebelum dinyatakan drop out."
        },
        {
            "user": "Apa batas waktu maksimal (drop out) bagi mahasiswa S1 untuk menyelesaikan masa studinya?",
            "assistant": "Batas waktu maksimal bagi mahasiswa S1 di UIN Ar-Raniry adalah 14 semester. Mahasiswa yang tidak mampu menyelesaikan studi dalam 14 semester akan dikenakan sanksi drop out (DO)."
        },
        {
            "user": "Apakah mungkin saya menyelesaikan kuliah S1 lebih cepat dari 8 semester di UIN Ar-Raniry?",
            "assistant": "Ya, sangat memungkinkan. Mahasiswa dapat lulus paling cepat dalam 7 (tujuh) semester apabila telah menyelesaikan seluruh beban 144–160 SKS dengan baik."
        },
        {
            "user": "Kak, semester paling cepet buat tamat S1 itu berapa lama ya di UIN Ar-Raniry?",
            "assistant": "Paling cepat mahasiswa jenjang S1 di UIN Ar-Raniry dapat lulus dalam 7 (tujuh) semester jika beban SKS telah terpenuhi seluruhnya."
        },
        {
            "user": "Kalo udah semester 14 belum selesai skripsi gimana min?",
            "assistant": "Batas maksimal studi S1 di UIN Ar-Raniry adalah 14 semester. Mahasiswa yang melewati batas waktu tersebut akan dikenakan sanksi drop-out (DO) sesuai ketentuan universitas."
        },

        # =========================================================================
        # TOPIK 4: EVALUASI KEBERHASILAN STUDI (TUGAS, ABSENSI, UTS, UAS)
        # =========================================================================
        {
            "user": "Komponen apa saja yang dinilai oleh dosen dalam evaluasi keberhasilan studi akhir semester?",
            "assistant": "Evaluasi keberhasilan studi di akhir semester memperhitungkan akumulasi nilai tugas-tugas terstruktur, persentase kehadiran perkuliahan (minimal 80%), nilai Ujian Tengah Semester (UTS), dan nilai Ujian Akhir Semester (UAS)."
        },
        {
            "user": "Bagaimana cara dosen menentukan nilai akhir mata kuliah mahasiswa?",
            "assistant": "Nilai akhir mata kuliah ditentukan dari gabungan nilai tugas terstruktur, persentase kehadiran (minimal 80%), nilai UTS, dan nilai UAS."
        },
        {
            "user": "Apakah nilai tugas harian berpengaruh ke nilai akhir semester?",
            "assistant": "Ya, nilai tugas sangat berpengaruh karena nilai akhir mata kuliah merupakan akumulasi dari tugas, kehadiran minimal 80%, UTS, dan UAS."
        },
        {
            "user": "Kapan evaluasi keberhasilan studi mahasiswa dilaksanakan?",
            "assistant": "Evaluasi keberhasilan studi dilaksanakan pada setiap akhir semester untuk mengevaluasi Indeks Prestasi (IP) semester dan kelulusan mata kuliah."
        },
        {
            "user": "Min, kalau pas UAS tiba-tiba saya sakit dan ga bisa ikut ujian, nilainya langsung E ya?",
            "assistant": "Tidak langsung otomatis bernilai E jika Anda menyertakan surat keterangan sakit tertulis resmi dari dokter/rumah sakit. Anda dapat mengajukan permohonan ujian susulan kepada dosen pengampu mata kuliah dengan persetujuan program studi."
        },

        # =========================================================================
        # TOPIK 5: SEMESTER ANTARA (AKSELERASI & REMEDIASI)
        # =========================================================================
        {
            "user": "Apa tujuan diadakannya Semester Antara di UIN Ar-Raniry?",
            "assistant": "Semester Antara bertujuan untuk dua hal: 1) Akselerasi atau percepatan masa studi bagi mahasiswa yang ingin lulus lebih cepat, dan 2) Remediasi atau perbaikan nilai mata kuliah yang belum memuaskan."
        },
        {
            "user": "Untuk apa mahasiswa mengambil Semester Antara?",
            "assistant": "Mahasiswa mengambil Semester Antara untuk mempercepat masa studi (akselerasi) atau untuk mengulang mata kuliah guna memperbaiki nilai (remediasi)."
        },
        {
            "user": "Kapan mahasiswa disarankan mengambil Semester Antara?",
            "assistant": "Semester Antara dilaksanakan di antara semester genap dan semester ganjil pada masa libur perkuliahan."
        },
        {
            "user": "Apakah Semester Antara bisa digunakan untuk memperbaiki nilai mata kuliah yang jelek?",
            "assistant": "Ya, betul. Salah satu fungsi utama Semester Antara di UIN Ar-Raniry adalah sarana remediasi nilai untuk memperbaiki mata kuliah dengan nilai yang belum memuaskan."
        },
        {
            "user": "Berapa beban SKS maksimal yang boleh diambil pada Semester Antara?",
            "assistant": "Beban studi maksimal yang dapat diambil mahasiswa pada Semester Antara adalah sebanyak 9 (sembilan) SKS."
        },

        # =========================================================================
        # TOPIK 6: PENASIHAT AKADEMIK (PA) & 4 KALI BIMBINGAN WAJIB
        # =========================================================================
        {
            "user": "Siapa itu Penasihat Akademik (PA) di UIN Ar-Raniry dan siapa yang mengangkatnya?",
            "assistant": "Penasihat Akademik (PA) adalah dosen tetap yang ditunjuk oleh Program Studi dan ditetapkan dengan Surat Keputusan (SK) Dekan untuk membimbing mahasiswa dalam proses pendidikan hingga selesai studi."
        },
        {
            "user": "Siapa yang menetapkan dosen Penasihat Akademik (PA)?",
            "assistant": "Dosen Penasihat Akademik (PA) ditetapkan secara resmi melalui Surat Keputusan (SK) Dekan fakultas masing-masing atas usulan Program Studi."
        },
        {
            "user": "Kapan saja jadwal konsultasi wajib antara mahasiswa dengan Penasihat Akademik (PA)?",
            "assistant": "Bimbingan wajib dengan Penasihat Akademik (PA) dilakukan minimal 4 (empat) kali dalam satu semester: 1) Awal semester saat pengisian dan penandatanganan KRS, 2) Pertengahan semester setelah UTS, 3) Menjelang pelaksanaan UAS, dan 4) Sewaktu-waktu apabila diperlukan konsultasi khusus."
        },
        {
            "user": "Berapa kali bimbingan wajib dengan dosen PA dalam satu semester?",
            "assistant": "Bimbingan dengan dosen Penasihat Akademik (PA) wajib dilakukan minimal 4 (empat) kali dalam satu semester."
        },
        {
            "user": "Apa tugas utama seorang Penasihat Akademik (PA)?",
            "assistant": "Tugas utama Penasihat Akademik (PA) adalah memberikan pertimbangan terkait pengambilan SKS dan KRS, memantau perkembangan studi mahasiswa, serta membantu memecahkan kendala atau hambatan akademik yang dihadapi mahasiswa."
        },
        {
            "user": "Kapan mahasiswa harus konsultasi KRS dengan dosen PA?",
            "assistant": "Konsultasi KRS dengan Penasihat Akademik (PA) wajib dilakukan pada awal semester baru sebelum masa perkuliahan dimulai untuk menyetujui mata kuliah dan jumlah SKS yang diambil."
        },
        {
            "user": "Kalo mau bimbingan KRS sama dosen PA biasanya kapan ya min?",
            "assistant": "Bimbingan KRS dengan Penasihat Akademik (PA) dilakukan pada awal semester saat masa pengisian Kartu Rencana Studi (KRS) sebelum perkuliahan aktif dimulai."
        },

        # =========================================================================
        # TOPIK 7: PROGRAM MA'HAD JAMI'AH (TAHSIN, TAHFIDZ, TSAQAFAH, BAHASA)
        # =========================================================================
        {
            "user": "Apa itu program Ma'had Jami'ah di UIN Ar-Raniry Banda Aceh?",
            "assistant": "Ma’had Jami’ah merupakan program pembinaan Al-Qur'an, penguatan bahasa asing, dan pembentukan akhlak mulia agar lulusan UIN Ar-Raniry memiliki kepribadian islami yang berakhlak karimah dan berakidah mantap."
        },
        {
            "user": "Apa tujuan utama dari didirikannya Ma'had Jami'ah di UIN Ar-Raniry?",
            "assistant": "Tujuan Ma'had Jami'ah adalah pembinaan pemantapan akidah, pembentukan akhlak mulia, penguatan baca dan tahfidz Al-Qur'an, serta pengembangan kemampuan bahasa asing bagi sivitas akademika."
        },
        {
            "user": "Sebutkan program-program pembinaan yang ada di Ma'had Jami'ah UIN Ar-Raniry!",
            "assistant": "Program pembinaan di Ma’had Jami’ah meliputi: 1) Tahsin dan Tahfidz Al-Qur'an, 2) Mentoring/Tsaqafah Islamiyah untuk pembinaan akhlak dan akidah, serta 3) Program Penguatan Bahasa Asing (Bahasa Arab dan Bahasa Inggris)."
        },
        {
            "user": "Apa saja kegiatan belajar di Ma'had Jami'ah UIN Ar-Raniry?",
            "assistant": "Kegiatan di Ma'had Jami'ah mencakup tiga pilar utama: bimbingan Tahsin dan Tahfidz Al-Qur'an, mentoring Tsaqafah Islamiyah (akidah dan akhlak), serta pelatihan intensif bahasa asing (Bahasa Arab dan Bahasa Inggris)."
        },
        {
            "user": "Apakah mahasiswa baru wajib mengikuti kegiatan di Ma'had Jami'ah?",
            "assistant": "Ya, program pembinaan Ma'had Jami'ah merupakan salah satu program wajib bagi mahasiswa baru di UIN Ar-Raniry untuk memastikan kompetensi baca Al-Qur'an, karakter islami, dan bahasa asing terpenuhi."
        },

        # =========================================================================
        # TOPIK 8: MERDEKA BELAJAR KAMPUS MERDEKA (MBKM - 9 BENTUK KEGIATAN)
        # =========================================================================
        {
            "user": "Apa saja bentuk kegiatan pembelajaran dalam Merdeka Belajar Kampus Merdeka (MBKM) di UIN Ar-Raniry?",
            "assistant": "Bentuk kegiatan pembelajaran MBKM di UIN Ar-Raniry mencakup 9 bentuk kegiatan: 1) Pertukaran Pelajar, 2) Magang / Praktik Kerja, 3) Asistensi Mengajar di Satuan Pendidikan, 4) Penelitian / Riset, 5) Proyek Kemanusiaan, 6) Kegiatan Wirausaha, 7) Studi / Proyek Independen, 8) Membangun Desa / KKN Tematik, dan 9) Program Bela Negara."
        },
        {
            "user": "Sebutkan 9 program kegiatan MBKM di UIN Ar-Raniry!",
            "assistant": "Sembilan kegiatan MBKM di UIN Ar-Raniry adalah: Pertukaran Pelajar, Magang/Praktik Kerja, Asistensi Mengajar, Penelitian/Riset, Proyek Kemanusiaan, Kegiatan Wirausaha, Studi/Proyek Independen, Membangun Desa/KKN Tematik, dan Program Bela Negara."
        },
        {
            "user": "Apa tujuan utama implementasi kurikulum MBKM di UIN Ar-Raniry?",
            "assistant": "Tujuan MBKM di UIN Ar-Raniry adalah memberikan kesempatan kepada mahasiswa untuk memperkaya wawasan, meningkatkan kompetensi di luar program studinya, serta memperoleh pengalaman kerja nyata di dunia industri dan masyarakat."
        },

        # =========================================================================
        # TOPIK 9: FAKULTAS, PROGRAM STUDI, DAN KURIKULUM OBE
        # =========================================================================
        {
            "user": "berapa fakultas yang ada di uin ar-raniry?",
            "assistant": "UIN Ar-Raniry Banda Aceh memiliki 9 (sembilan) Fakultas dan 1 Program Pascasarjana dengan total 54 Program Studi."
        },
        {
            "user": "Ada berapa fakultas dan jenjang program studi di UIN Ar-Raniry Banda Aceh?",
            "assistant": "UIN Ar-Raniry Banda Aceh menyelenggarakan pendidikan pada jenjang Sarjana (S1), Profesi, Magister (S2), dan Doktor (S3) melalui 54 Program Studi yang tersebar di 9 Fakultas dan 1 Pascasarjana."
        },
        {
            "user": "fakultas di uin ada brp min?",
            "assistant": "UIN Ar-Raniry memiliki 9 Fakultas dan 1 Program Pascasarjana yang menaungi 54 Program Studi."
        },
        {
            "user": "Prinsip pembelajaran apa yang diterapkan dalam kurikulum UIN Ar-Raniry?",
            "assistant": "Prinsip pembelajaran yang diterapkan di UIN Ar-Raniry adalah Student Centered Learning (SCL) dan Outcome Based Education (OBE), di mana mahasiswa berfokus pada pencapaian luaran kompetensi dan kemandirian belajar."
        },
        {
            "user": "Dasar regulasi apa yang digunakan UIN Ar-Raniry dalam menyusun kurikulum akademiknya?",
            "assistant": "Kurikulum UIN Ar-Raniry disusun berdasarkan Standar Nasional Pendidikan Tinggi (SN-Dikti), Kerangka Kualifikasi Nasional Indonesia (KKNI), dan SK Menteri Agama Nomor 353 Tahun 2004 serta panduan MBKM Kemendikbudristek."
        },

        # =========================================================================
        # TOPIK 10: CUTI AKADEMIK DAN PENGHENTIAN STUDI SEMENTARA
        # =========================================================================
        {
            "user": "Apa syarat mahasiswa boleh mengajukan cuti akademik di UIN Ar-Raniry?",
            "assistant": "Mahasiswa diperbolehkan mengajukan cuti akademik setelah sekurang-kurangnya menempuh perkuliahan selama 2 (dua) semester berturut-turut, kecuali karena alasan sakit atau penugasan negara."
        },
        {
            "user": "Berapa semester batas maksimal cuti akademik yang diizinkan?",
            "assistant": "Cuti akademik di UIN Ar-Raniry diberikan paling lama untuk 2 (dua) semester selama masa studi, dan masa cuti tersebut tidak diperhitungkan dalam batas maksimal masa studi."
        },
        {
            "user": "Apakah cuti kuliah dihitung dalam masa drop out (DO)?",
            "assistant": "Tidak. Masa cuti akademik yang resmi disetujui tidak diperhitungkan dalam batas maksimal masa studi (14 semester untuk S1)."
        },

        # =========================================================================
        # TOPIK 11: PERTANYAAN OUT-OF-DOMAIN (PENCEGAHAN HALUSINASI)
        # =========================================================================
        {
            "user": "Berapa biaya sewa kantin atau biaya parkir motor di UIN Ar-Raniry per semester?",
            "assistant": "Informasi mengenai biaya sewa kantin atau retribusi parkir tidak diatur dalam Buku Pedoman Akademik UIN Ar-Raniry 2023. Silakan menghubungi bagian umum dan perlengkapan kampus."
        },
        {
            "user": "Siapa pemenang turnamen futsal mahasiswa UIN Ar-Raniry tahun ini?",
            "assistant": "Informasi mengenai turnamen olahraga tidak tercantum dalam Buku Pedoman Akademik UIN Ar-Raniry. Dokumen ini hanya memuat regulasi kurikulum, perkuliahan, dan administrasi akademik."
        },
        {
            "user": "Bagaimana cara memesan tiket bus trans koetaradja dari halte UIN Ar-Raniry?",
            "assistant": "Hal tersebut berada di luar cakupan Buku Pedoman Akademik UIN Ar-Raniry. Dokumen ini secara khusus mengatur ketentuan proses pembelajaran dan kegiatan kurikuler universitas."
        },
        {
            "user": "Berapa harga seragam wisuda di UIN Ar-Raniry?",
            "assistant": "Informasi mengenai tarif perlengkapan wisuda tidak diatur dalam Buku Pedoman Akademik UIN Ar-Raniry 2023. Silakan menghubungi panitia wisuda atau bagian akademik fakultas Anda."
        },
        {
            "user": "apa menu makanan di kantin kampus uin?",
            "assistant": "Informasi seputar menu makanan di kantin kampus tidak termuat dalam Buku Pedoman Akademik UIN Ar-Raniry 2023."
        }
    ]
    
    formatted_dataset = []
    for pair in qa_pairs:
        formatted_dataset.append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": pair["user"]},
                {"role": "assistant", "content": pair["assistant"]}
            ]
        })
        
    random.seed(42)
    random.shuffle(formatted_dataset)
    
    split_idx = int(len(formatted_dataset) * 0.8)
    train_data = formatted_dataset[:split_idx]
    val_data = formatted_dataset[split_idx:]
    
    with open(output_train, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    with open(output_val, "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"[+] Total data sampel: {len(formatted_dataset)}")
    print(f"[+] Data train ({len(train_data)}) disimpan ke: {output_train}")
    print(f"[+] Data validation ({len(val_data)}) disimpan ke: {output_val}")

if __name__ == "__main__":
    build_instruction_dataset()

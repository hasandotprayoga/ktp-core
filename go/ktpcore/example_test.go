package ktpcore_test

import (
	"fmt"
	"log"

	"github.com/hasandotprayoga/ktp-core-go/ktpcore"
)

// Read a KTP photo once the models are in /opt/ktp-models (see cmd/ktpcore-models).
func Example() {
	r, err := ktpcore.New(ktpcore.Config{ModelDir: "/opt/ktp-models"})
	if err != nil {
		log.Fatal(err)
	}
	defer r.Close()

	ktp, err := r.ReadFile("ktp.jpg")
	if ktpcore.IsCode(err, "INVALID_IMAGE") {
		log.Fatal("not an image, ask for another photo")
	} else if err != nil {
		log.Fatal(err)
	}
	if len(ktp.Issues) > 0 {
		fmt.Println("check by hand:", ktp.Issues)
	}
	fmt.Println(ktp.Fields.NIK, ktp.Fields.Nama)
}

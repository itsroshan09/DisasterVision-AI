import java.io.*;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

/** Cache structural features in original TSV order for validation studies. */
public class ExportFeatures {
    static void write(Path path, List<Forest.Sample> rows) throws IOException {
        try (var w = Files.newBufferedWriter(path, StandardOpenOption.CREATE_NEW)) {
            for (var row : rows) {
                w.write(Integer.toString(row.label()));
                for (double x : row.x()) {
                    if (!Double.isFinite(x)) throw new IOException("Nonfinite feature");
                    w.write("\t" + x);
                }
                w.newLine();
            }
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 3) throw new IllegalArgumentException("ExportFeatures split run004 output");
        Path split = Path.of(args[0]), run = Path.of(args[1]), out = Path.of(args[2]);
        if (Files.exists(out)) throw new FileAlreadyExistsException(out.toString());
        var source = Files.readAllLines(run.resolve("sha256.txt"));
        var hashes = new ArrayList<String>();
        for (String file : List.of("fit.tsv","val.tsv","tiles.csv","split.json","votes.tsv")) {
            String entry = Benchmark.digest((file.equals("votes.tsv") ? run : split).resolve(file))+"  "+file;
            if (!source.contains(entry)) throw new IOException("Changed input " + file);
            hashes.add(entry);
        }
        ImageIO.setUseCache(false);
        var seen = new HashSet<String>();
        var fit = FeatureStudy.read(split.resolve("fit.tsv"),seen).structure();
        var val = FeatureStudy.read(split.resolve("val.tsv"),seen).structure();
        var forest = Forest.trainBalanced(fit);
        try (var r = Files.newBufferedReader(run.resolve("votes.tsv"))) {
            r.readLine();
            int i = 0;
            for (var row : val) {
                String line = r.readLine();
                if (line == null) throw new IOException("Missing votes");
                int[] a = Arrays.stream(line.split("\t",-1)).mapToInt(Integer::parseInt).toArray();
                if (a.length != 10 || a[0] != ++i || a[1] != row.label()
                    || !Arrays.equals(forest.votes(row.x()),Arrays.copyOfRange(a,6,10)))
                    throw new IOException("M5.4 mismatch at row " + i);
            }
            if (r.readLine() != null) throw new IOException("Extra votes");
        }
        Files.createDirectories(out.toAbsolutePath().getParent());
        Files.createDirectory(out);
        write(out.resolve("fit.features.tsv"),fit);
        write(out.resolve("val.features.tsv"),val);
        for (String f : List.of("fit.features.tsv","val.features.tsv"))
            hashes.add(Benchmark.digest(out.resolve(f))+"  "+f);
        Files.write(out.resolve("sha256.txt"), hashes);
        System.out.println("Verified all M5.4 structural votes and exported features to " + out);
    }
}

import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Small bagged CART ensemble for paired-region features. */
final class Forest {
    record Sample(double[] x, int label) {}
    record Node(int axis, double cut, Node left, Node right) {
        int predict(double[] x) {
            return axis < 0 ? (int) cut : (x[axis] <= cut ? left : right).predict(x);
        }
        void write(DataOutputStream out) throws IOException {
            out.writeInt(axis);
            out.writeDouble(cut);
            if (axis >= 0) { left.write(out); right.write(out); }
        }
        static Node read(DataInputStream in, int depth) throws IOException {
            int a = in.readInt();
            double c = in.readDouble();
            if (depth > 12 || a < -1 || a >= 10 || !Double.isFinite(c) ||
                (a == -1 && (c < 0 || c > 3 || c != (int)c))) throw new IOException("Invalid tree");
            return a < 0 ? new Node(a,c,null,null) : new Node(a,c,read(in,depth+1),read(in,depth+1));
        }
    }
    private final List<Node> trees = new ArrayList<>();
    private final Random rng = new Random(93);

    static Forest train(List<Sample> rows) {
        Forest f = new Forest();
        for (int i=0;i<35;i++) {
            var bag = new ArrayList<Sample>();
            for (int j=0;j<Math.min(6000,rows.size());j++)
                bag.add(rows.get(f.rng.nextInt(rows.size())));
            f.trees.add(f.grow(bag,0));
        }
        return f;
    }
    // Research-only alternative. Retain the original tree count, bag size and CART settings.
    static Forest trainBalanced(List<Sample> rows) {
        List<List<Sample>> groups = new ArrayList<>();
        for (int c=0;c<4;c++) groups.add(new ArrayList<>());
        for (Sample sample:rows) groups.get(sample.label()).add(sample);
        if (groups.stream().anyMatch(List::isEmpty))
            throw new IllegalArgumentException("Balanced sampling requires all four classes");
        Forest f = new Forest();
        for (int i=0;i<35;i++)
            f.trees.add(f.grow(f.balancedBag(groups,Math.min(6000,rows.size())),0));
        return f;
    }

    List<Sample> balancedBag(List<List<Sample>> groups,int size) {
        var bag = new ArrayList<Sample>(size);
        int offset = rng.nextInt(4);
        for (int j=0;j<size;j++) {
            var group = groups.get((offset+j)%4);
            bag.add(group.get(rng.nextInt(group.size())));
        }
        Collections.shuffle(bag,rng);
        return bag;
    }

    private Node grow(List<Sample> rows, int depth) {
        int[] n = new int[4];
        for (Sample s:rows) n[s.label]++;
        int mode = argmax(n);
        Node leaf = new Node(-1,mode,null,null);
        if (depth==12 || rows.size()<8 || n[mode]==rows.size()) return leaf;
        int axis=-1;
        double cut=0, best=purity(n,rows.size());
        for (int i=0;i<32;i++) {
            int a=rng.nextInt(10);
            double threshold=rows.get(rng.nextInt(rows.size())).x[a];
            int[] l=new int[4], r=n.clone();
            int count=0;
            for (Sample s:rows) if (s.x[a]<=threshold) {
                count++; l[s.label]++; r[s.label]--;
            }
            if (count<2 || count>rows.size()-2) continue;
            double score=purity(l,count)+purity(r,rows.size()-count);
            if (score>best) { best=score; axis=a; cut=threshold; }
        }
        if (axis<0) return leaf;
        List<Sample> l=new ArrayList<>(), r=new ArrayList<>();
        for (Sample s:rows) (s.x[axis]<=cut?l:r).add(s);
        return new Node(axis,cut,grow(l,depth+1),grow(r,depth+1));
    }
    private static double purity(int[] counts,int size) {
        double sum=0;
        for(int n:counts) sum+=(double)n*n;
        return sum/size;
    }
    static int argmax(int[] counts) {
        int best=0;
        for(int i=1;i<counts.length;i++) if(counts[i]>counts[best]) best=i;
        return best;
    }
    int[] votes(double[] x) {
        int[] v=new int[4];
        for(Node t:trees) v[t.predict(x)]++;
        return v;
    }
    void save(Path file) throws IOException {
        try(var out=new DataOutputStream(Files.newOutputStream(file))) {
            out.writeUTF("DV-RGB-1");
            for(Node t:trees) t.write(out);
        }
    }
    static Forest load(Path file) throws IOException {
        Forest f=new Forest();
        try(var in=new DataInputStream(Files.newInputStream(file))) {
            if(!in.readUTF().equals("DV-RGB-1")) throw new IOException("Incompatible model");
            for(int i=0;i<35;i++) f.trees.add(Node.read(in,0));
        }
        return f;
    }
}
